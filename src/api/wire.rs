//! One HTTP request per connection, on a thread of its own, which also turns it into tokens and writes the reply. The model
//! stays on its CUDA thread. The number of connections is bounded, and that of waiting replies.
use super::*;
use std::{
    cell::RefCell,
    io::{BufRead, BufReader, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant},
};
const HEADER: usize = 16 << 10;
const BODY: usize = 1 << 20;
/// Bytes and JSON values for each token of the context, where that is more: escaped text, function calls and thoughts that
/// the model does not read again, or tokens as numbers.
const EACH: (usize, usize) = (16, 2);
/// The same for a model that reads images.
const PICTURES: usize = 64 << 20;
const CONNECTIONS: usize = 256;
pub(super) enum Frame {
    Json(u16, J),
    Event(String),
}
/// Where a reply goes.
pub(super) struct Reply<'a> {
    pub write: RefCell<&'a mut dyn FnMut(Frame) -> io::Result<()>>,
    /// Whether the client has left.
    pub left: &'a dyn Fn() -> bool,
}
impl Reply<'_> {
    fn put(&self, f: Frame) -> Result<()> {
        (self.write.borrow_mut())(f).map_err(|_| Fault::closed())
    }
    pub fn gone(&self) -> bool {
        (self.left)()
    }
    pub fn send(&self, j: J) -> Result<()> {
        self.put(Frame::Json(200, j))
    }
    pub fn event(&self, kind: Option<&str>, data: &str) -> Result<()> {
        let prefix = kind.map(|s| format!("event: {s}\n")).unwrap_or_default();
        self.put(Frame::Event(format!("{prefix}data: {data}\n\n")))
    }
}
/// Whether the other side has closed the connection.
fn left(socket: &TcpStream) -> bool {
    let seen = socket.set_nonblocking(true).and_then(|()| socket.peek(&mut [0]));
    let back = socket.set_nonblocking(false);
    match seen {
        Ok(n) => n == 0 || back.is_err(),
        Err(e) => e.kind() != io::ErrorKind::WouldBlock,
    }
}
/// Writes a reply, in one piece or as a stream of events.
fn respond(socket: &TcpStream, run: impl FnOnce(&Reply) -> Result<()>) -> Result<()> {
    let mut streaming = false;
    let mut write = |f: Frame| {
        let mut to = socket;
        match f {
            Frame::Json(status, j) => response(&mut to, status, j),
            Frame::Event(data) if streaming => to.write_all(data.as_bytes()),
            Frame::Event(data) => {
                streaming = true;
                to.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nConnection: close\r\n\r\n{data}").as_bytes())
            }
        }
    };
    let result = run(&Reply { write: RefCell::new(&mut write), left: &|| left(socket) });
    match result {
        // The status is sent already.
        Err(f) if streaming && f.status != 0 => {
            let mut to = socket;
            write!(to, "event: error\ndata: {}\n\n", f.json()).map_err(|_| Fault::closed())
        }
        r => r,
    }
}
fn response(socket: &mut impl Write, status: u16, j: J) -> io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        501 => "Not Implemented",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        _ => "Error",
    };
    let body = j.to_string();
    write!(
        socket,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}
fn line(reader: &mut impl BufRead, remaining: &mut usize) -> Result<String> {
    let mut bytes = Vec::new();
    reader
        .take(*remaining as u64)
        .read_until(b'\n', &mut bytes)
        .map_err(|_| Fault::bad("incomplete header"))?;
    *remaining -= bytes.len();
    if !bytes.ends_with(b"\r\n") || !bytes.is_ascii() {
        return Err(Fault::bad("invalid HTTP header or header too long"));
    }
    bytes.truncate(bytes.len() - 2);
    String::from_utf8(bytes).map_err(|_| Fault::bad("invalid header"))
}
fn authorized(value: &str, key: &str) -> bool {
    let Some((scheme, token)) = value.split_once(' ') else {
        return false;
    };
    scheme.eq_ignore_ascii_case("bearer")
        && token.len() == key.len()
        && token
            .bytes()
            .zip(key.bytes())
            .fold(0u8, |d, (a, b)| d | (a ^ b))
            == 0
}
fn read_body(reader: &mut impl BufRead, len: Option<usize>, chunked: bool, most: usize) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    let mut remaining = HEADER;
    if chunked && len.is_some() {
        return Err(Fault::bad("ambiguous request length"));
    }
    loop {
        let n = if chunked {
            let raw = line(reader, &mut remaining)?;
            if !raw.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(Fault::bad("invalid chunk"));
            }
            usize::from_str_radix(&raw, 16).map_err(|_| Fault::bad("invalid chunk size"))?
        } else {
            len.ok_or_else(|| Fault::bad("missing Content-Length"))?
        };
        if n > most - body.len() {
            return Err(Fault::new(413, &format!("request exceeds {} MiB", most >> 20)));
        }
        let start = body.len();
        body.resize(start + n, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|_| Fault::bad("incomplete request body"))?;
        if !chunked {
            break;
        }
        if !line(reader, &mut remaining)?.is_empty() {
            return Err(Fault::bad("expected chunk delimiter"));
        }
        if n == 0 {
            break;
        }
    }
    Ok(body)
}
/// The most bytes and JSON values of a request.
fn limits(context: usize, images: bool) -> (usize, usize) {
    let bytes = BODY.max(context.saturating_mul(EACH.0));
    (bytes + if images { PICTURES } else { 0 }, json::VALUES.max(context.saturating_mul(EACH.1)))
}
struct Deadline<'a> {
    socket: &'a mut TcpStream,
    end: Instant,
}
impl Read for Deadline<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let left = self
            .end
            .checked_duration_since(Instant::now())
            .ok_or(io::ErrorKind::TimedOut)?;
        self.socket.set_read_timeout(Some(left))?;
        self.socket.read(buf)
    }
}
struct Catalog {
    front: Front,
    key: Option<String>,
    created: u64,
    card: Arc<oecp::Card>,
}
fn handle(socket: &mut TcpStream, catalog: &Catalog) -> Result<()> {
    let images = catalog.front.cutter.is_some();
    let mut reader = BufReader::new(Deadline {
        socket,
        // Images take longer on a slow network.
        end: Instant::now() + Duration::from_secs(if images { 60 } else { 15 }),
    });
    let mut limit = HEADER;
    let first = line(&mut reader, &mut limit)?;
    let mut fields = first.split(' ');
    let (Some(method), Some(target), Some("HTTP/1.1" | "HTTP/1.0"), None) =
        (fields.next(), fields.next(), fields.next(), fields.next())
    else {
        return Err(Fault::bad("invalid HTTP request line"));
    };
    let path = target.split('?').next().unwrap();
    let mut len = None;
    let mut chunked = false;
    let mut auth = None;
    let mut json = true;
    loop {
        let h = line(&mut reader, &mut limit)?;
        if h.is_empty() {
            break;
        }
        let (k, v) = h
            .split_once(':')
            .ok_or_else(|| Fault::bad("invalid header"))?;
        if k.is_empty()
            || !k
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
        {
            return Err(Fault::bad("invalid header name"));
        }
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-length" if len.is_none() => {
                len = Some(
                    v.parse::<usize>()
                        .map_err(|_| Fault::bad("invalid Content-Length"))?,
                );
            }
            "transfer-encoding" if !chunked && v.eq_ignore_ascii_case("chunked") => chunked = true,
            "authorization" if auth.is_none() => auth = Some(v.to_owned()),
            "authorization" | "content-length" | "transfer-encoding" => {
                return Err(Fault::bad("duplicate header or unsupported encoding"));
            }
            "content-type" => {
                json = v
                    .split(';')
                    .next()
                    .unwrap()
                    .trim()
                    .eq_ignore_ascii_case("application/json")
            }
            "content-encoding" if !v.eq_ignore_ascii_case("identity") => {
                return Err(Fault::new(415, "compressed bodies unsupported"));
            }
            "expect" if v.eq_ignore_ascii_case("100-continue") => {
                return Err(Fault::bad("send the request body without Expect"));
            }
            _ => {}
        }
    }
    if method == "GET" && path == "/health" {
        return response(socket, 200, obj!("status"=>"ok")).map_err(|_| Fault::closed());
    }
    if let Some(key) = &catalog.key
        && !authorized(auth.as_deref().unwrap_or(""), key)
    {
        return Err(Fault::new(401, "invalid bearer token"));
    }
    if matches!(path, "/metrics" | "/metrics/") {
        if method != "GET" {
            return Err(Fault::new(405, "expected GET"));
        }
        let body = catalog.front.metrics.render(&catalog.front.name);
        return write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n{body}",body.len()).map_err(|_| Fault::closed());
    }
    if path == "/v1/models" || path.starts_with("/v1/models/") {
        if method != "GET" {
            return Err(Fault::new(405, "expected GET"));
        }
        let model = obj!("id"=>catalog.front.name.as_str(),"object"=>"model","created"=>catalog.created,"owned_by"=>"passivator");
        let result = if path == "/v1/models" {
            obj!("object"=>"list","data"=>vec![model])
        } else if path.strip_prefix("/v1/models/") == Some(&catalog.front.name) {
            model
        } else {
            return Err(Fault::new(404, "unknown model"));
        };
        return response(socket, 200, result).map_err(|_| Fault::closed());
    }
    if let Some((status, j)) = catalog.card.get(method, path, &catalog.front.metrics) {
        // An answer to a body that nobody reads can get lost.
        if len.is_some() || chunked {
            read_body(&mut reader, len, chunked, BODY)?;
        }
        return response(socket, status, j).map_err(|_| Fault::closed());
    }
    if !matches!(
        path,
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses" | "/v1/embeddings"
    ) {
        return Err(Fault::new(404, "unknown endpoint"));
    }
    if method != "POST" {
        return Err(Fault::new(405, "expected POST"));
    }
    if !json {
        return Err(Fault::new(415, "expected application/json"));
    }
    let (most, values) = limits(catalog.front.context, images);
    let body = J::parse_most(&read_body(&mut reader, len, chunked, most)?, values)
        .ok_or_else(|| Fault::bad("invalid JSON"))?;
    if !matches!(body, J::Object(_)) {
        return Err(Fault::bad("expected a JSON object"));
    }
    respond(socket, |reply| catalog.front.run(path, &body, reply))
}

/// Opens the port, and serves it from other threads.
pub(super) fn listen(front: Front, addr: SocketAddr, key: Option<String>, mut card: oecp::Card) -> io::Result<()> {
    if key
        .as_ref()
        .is_some_and(|k| k.is_empty() || !k.bytes().all(|b| b.is_ascii_graphic()))
    {
        return Err(io::Error::other("the API key must be visible ASCII characters without spaces"));
    }
    let listener = TcpListener::bind(addr)?;
    if !addr.ip().is_loopback() && key.is_none() {
        eprintln!("Anyone who can reach {addr} can use this server. --api-key-file asks for a key");
    }
    card.addr = listener.local_addr()?;
    let card = Arc::new(card);
    oecp::listen(card.clone(), front.metrics.clone(), front.calls.clone())?;
    let catalog = Arc::new(Catalog {
        front,
        key,
        created: now(),
        card,
    });
    eprintln!(
        "Passivator listening on http://{}/v1",
        listener.local_addr()?
    );
    thread::spawn(move || {
        let active = Arc::new(AtomicUsize::new(0));
        for conn in listener.incoming() {
            let Ok(mut socket) = conn else { continue };
            let _ = socket.set_nodelay(true);
            let _ = socket.set_write_timeout(Some(Duration::from_secs(10)));
            if active.load(Ordering::Relaxed) >= CONNECTIONS {
                let _ = response(&mut socket, 429, Fault::new(429, "server busy").json());
                continue;
            }
            let count = active.clone();
            let catalog = catalog.clone();
            count.fetch_add(1, Ordering::Relaxed);
            thread::spawn(move || {
                if let Err(f) = handle(&mut socket, &catalog)
                    && f.status != 0
                {
                    let _ = response(&mut socket, f.status, f.json());
                }
                count.fetch_sub(1, Ordering::Relaxed);
            });
        }
    });
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn framing() {
        assert_eq!(
            read_body(&mut &b"2\r\nhi\r\n0\r\n\r\n"[..], None, true, BODY).unwrap(),
            b"hi"
        );
        assert!(read_body(&mut &b""[..], Some(1), true, BODY).is_err());
        assert!(read_body(&mut &b""[..], Some(BODY + 1), false, BODY).is_err());
        // Every token of a long context can come as a number.
        assert_eq!(limits(4096, false), (BODY, json::VALUES));
        let (bytes, values) = limits(200_000, false);
        let ids = format!("[{}]", vec!["199999"; 200_000].join(", "));
        assert!(ids.len() <= bytes && J::parse(ids.as_bytes()).is_none() && J::parse_most(ids.as_bytes(), values).is_some());
        assert!(authorized("Bearer test", "test"));
        assert!(!authorized("Bearer test2", "test"));
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires loopback TCP"]
fn loopback_http() {
    let catalog = Catalog {
        front: checks::front("test").0,
        key: Some("local".into()),
        created: 42,
        card: Arc::new(checks::card()),
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    for (request, status, marker) in [
        (
            "GET /metrics HTTP/1.1\r\nHost: local\r\n\r\n",
            401,
            "invalid_api_key",
        ),
        (
            "GET /metrics HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer local\r\n\r\n",
            200,
            "vllm:prompt_tokens_total{model_name=\"test\",engine=\"0\"} 0",
        ),
        (
            "GET /v1/models HTTP/1.1\r\nHost: local\r\n\r\n",
            401,
            "invalid_api_key",
        ),
        (
            "GET /v1/models HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer local\r\n\r\n",
            200,
            "test",
        ),
        (
            "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer local\r\nTransfer-Encoding: chunked\r\n\r\n10\r\n{\"model\":\"else\"}\r\n0\r\n\r\n",
            404,
            "unknown model",
        ),
        (
            "GET /.well-known/oecp HTTP/1.1\r\nHost: local\r\n\r\n",
            401,
            "invalid_api_key",
        ),
        (
            "GET /.well-known/oecp HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer local\r\n\r\n",
            200,
            "\"supported_levels\":[0]",
        ),
        (
            "GET /v1/oecp/stats HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer local\r\n\r\n",
            200,
            "\"prefix_tokens_reused\":0",
        ),
        (
            "POST /v1/oecp/session/open HTTP/1.1\r\nHost: local\r\nAuthorization: Bearer local\r\nContent-Length: 2\r\n\r\n{}",
            501,
            "\"code\":1,\"name\":\"OECP_ERR_UNSUPPORTED\"",
        ),
    ] {
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (mut socket, _) = listener.accept().unwrap();
        client.write_all(request.as_bytes()).unwrap();
        if let Err(f) = handle(&mut socket, &catalog) {
            response(&mut socket, f.status, f.json()).unwrap();
        }
        drop(socket);
        let mut result = String::new();
        client.read_to_string(&mut result).unwrap();
        assert!(result.starts_with(&format!("HTTP/1.1 {status} ")));
        assert!(result.contains(marker));
    }
}
