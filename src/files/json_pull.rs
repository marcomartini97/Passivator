//! Pull reader for JSON held in memory. Callers visit the fields they need and skip the rest without building a tree.
use std::io::{self, Error, ErrorKind};

const MAX_DEPTH: u8 = 64;

pub(crate) struct Json<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Json<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn error(&self, msg: &str) -> Error {
        Error::new(
            ErrorKind::InvalidData,
            format!("JSON byte {}: {msg}", self.pos),
        )
    }

    /// Next significant byte, without consuming it. Zero at the end of input.
    pub fn peek(&mut self) -> u8 {
        while let Some(b' ' | b'\t' | b'\r' | b'\n') = self.bytes.get(self.pos) {
            self.pos += 1;
        }
        self.bytes.get(self.pos).copied().unwrap_or(0)
    }

    fn take(&mut self, want: u8) -> bool {
        let found = self.peek() == want;
        self.pos += usize::from(found);
        found
    }

    fn expect(&mut self, want: u8) -> io::Result<()> {
        if self.take(want) {
            Ok(())
        } else {
            Err(self.error(&format!("expected {:?}", want as char)))
        }
    }

    pub fn finish(&mut self) -> io::Result<()> {
        self.peek();
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err(self.error("trailing data"))
        }
    }

    /// Visit each key. The callback must consume exactly one value.
    pub fn object(
        &mut self,
        mut visit: impl FnMut(&mut Self, String) -> io::Result<()>,
    ) -> io::Result<()> {
        self.expect(b'{')?;
        if self.take(b'}') {
            return Ok(());
        }
        loop {
            let key = self.string()?;
            self.expect(b':')?;
            visit(self, key)?;
            if self.take(b'}') {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }

    /// Visit each element. The callback must consume exactly one value.
    pub fn array(&mut self, mut visit: impl FnMut(&mut Self) -> io::Result<()>) -> io::Result<()> {
        self.expect(b'[')?;
        if self.take(b']') {
            return Ok(());
        }
        loop {
            visit(self)?;
            if self.take(b']') {
                return Ok(());
            }
            self.expect(b',')?;
        }
    }

    fn hex(&mut self) -> io::Result<u32> {
        let mut value = 0;
        for _ in 0..4 {
            let digit = self
                .bytes
                .get(self.pos)
                .and_then(|&b| (b as char).to_digit(16))
                .ok_or_else(|| self.error("invalid unicode escape"))?;
            value = value * 16 + digit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn escape(&mut self) -> io::Result<char> {
        let code = self.bytes.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        Ok(match code {
            b'"' | b'\\' | b'/' => code as char,
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => {
                let mut value = self.hex()?;
                if (0xd800..0xdc00).contains(&value) && self.bytes[self.pos..].starts_with(b"\\u") {
                    self.pos += 2;
                    let low = self.hex()?;
                    if !(0xdc00..0xe000).contains(&low) {
                        return Err(self.error("unpaired surrogate"));
                    }
                    value = 0x10000 + ((value - 0xd800) << 10) + (low - 0xdc00);
                }
                char::from_u32(value).ok_or_else(|| self.error("unpaired surrogate"))?
            }
            _ => return Err(self.error("invalid escape")),
        })
    }

    pub fn string(&mut self) -> io::Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while !matches!(self.bytes.get(self.pos), None | Some(0..=31 | b'"' | b'\\')) {
                self.pos += 1;
            }
            out.push_str(
                std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| self.error("invalid UTF-8"))?,
            );
            match self.bytes.get(self.pos) {
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    out.push(self.escape()?);
                }
                _ => return Err(self.error("unterminated string")),
            }
        }
    }

    fn digits(&mut self) -> io::Result<()> {
        let start = self.pos;
        while self.bytes.get(self.pos).is_some_and(u8::is_ascii_digit) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.error("expected a digit"));
        }
        Ok(())
    }

    /// The literal text of a number, so that callers choose the type and keep full precision.
    pub fn number(&mut self) -> io::Result<&'a str> {
        self.peek();
        let start = self.pos;
        let at = |s: &Self, set: &[u8]| s.bytes.get(s.pos).is_some_and(|b| set.contains(b));
        self.pos += usize::from(at(self, b"-"));
        if at(self, b"0") {
            self.pos += 1;
        } else {
            self.digits()?;
        }
        if at(self, b".") {
            self.pos += 1;
            self.digits()?;
        }
        if at(self, b"eE") {
            self.pos += 1;
            self.pos += usize::from(at(self, b"+-"));
            self.digits()?;
        }
        std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| self.error("invalid number"))
    }

    pub fn unsigned(&mut self) -> io::Result<u64> {
        let text = self.number()?;
        text.parse()
            .map_err(|_| self.error("expected an unsigned integer"))
    }

    pub fn literal(&mut self) -> io::Result<Option<bool>> {
        self.peek();
        for (word, value) in [("true", Some(true)), ("false", Some(false)), ("null", None)] {
            if self.bytes[self.pos..].starts_with(word.as_bytes()) {
                self.pos += word.len();
                return Ok(value);
            }
        }
        Err(self.error("unexpected token"))
    }

    pub fn skip(&mut self) -> io::Result<()> {
        self.skip_nested(0)
    }

    fn skip_nested(&mut self, depth: u8) -> io::Result<()> {
        if depth > MAX_DEPTH {
            return Err(self.error("nesting limit"));
        }
        match self.peek() {
            b'{' => self.object(|r, _| r.skip_nested(depth + 1)),
            b'[' => self.array(|r| r.skip_nested(depth + 1)),
            b'"' => self.string().map(drop),
            b'-' | b'0'..=b'9' => self.number().map(drop),
            _ => self.literal().map(drop),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid(text: &str) -> bool {
        let mut r = Json::new(text.as_bytes());
        r.skip().and_then(|_| r.finish()).is_ok()
    }

    #[test]
    fn accepts_only_json() {
        for good in ["{}", " [ ] ", r#"{"a":[1,-0.5e+3,null,true,"x"]}"#, "0"] {
            assert!(valid(good), "{good}");
        }
        for bad in [
            "", "[1,]", "{\"a\"}", "01", "1.", "1e", "tru", "1 2", "[", "\"", "\"\\x\"", "- 1",
        ] {
            assert!(!valid(bad), "{bad}");
        }
        assert!(!valid(&"[".repeat(1000)));
    }

    #[test]
    fn decodes_strings() {
        let decode = |s: &str| Json::new(s.as_bytes()).string();
        assert_eq!(
            decode(r#""a\n\u00e9\ud83d\udc08é""#).unwrap(),
            "a\n\u{e9}🐈é"
        );
        assert!(decode(r#""\ud83d""#).is_err());
        assert!(decode(r#""\ud83dA""#).is_err());
        assert!(decode("\"raw\nline\"").is_err());
    }
}
