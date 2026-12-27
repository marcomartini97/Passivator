//! Strict JSON with bounded depth and node count. Fields keep their order. Duplicate keys are invalid.
use std::fmt::{self, Write};
/// The most values of a text, if nothing else is said.
pub(super) const VALUES: usize = 100_000;
#[derive(Clone, Debug, PartialEq)]
pub(super) enum J {
    Null,
    Bool(bool),
    Number(String),
    Text(String),
    Array(Vec<J>),
    Object(Vec<(String, J)>),
}
impl J {
    pub fn get(&self, key: &str) -> &Self {
        if let Self::Object(m) = self {
            m.iter().find(|f| f.0 == key).map_or(&Self::Null, |f| &f.1)
        } else {
            &Self::Null
        }
    }
    pub fn text(&self) -> Option<&str> {
        if let Self::Text(t) = self {
            Some(t)
        } else {
            None
        }
    }
    pub fn number<T: std::str::FromStr>(&self) -> Option<T> {
        if let Self::Number(t) = self {
            t.parse().ok()
        } else {
            None
        }
    }
    pub fn null(&self) -> bool {
        matches!(self, Self::Null)
    }
    pub fn set(&mut self, key: &str, value: impl Into<J>) {
        if let Self::Object(m) = self {
            let value = value.into();
            match m.iter_mut().find(|f| f.0 == key) {
                Some(f) => f.1 = value,
                None => m.push((key.to_owned(), value)),
            }
        }
    }
    pub fn parse(b: &[u8]) -> Option<Self> {
        Self::parse_most(b, VALUES)
    }
    /// With at most so many values.
    pub fn parse_most(b: &[u8], values: usize) -> Option<Self> {
        let (value, n) = Self::lead_most(b, values)?;
        (n == b.len()).then_some(value)
    }
    /// The value at the beginning, and where what follows it starts.
    pub fn lead(b: &[u8]) -> Option<(Self, usize)> {
        Self::lead_most(b, VALUES)
    }
    fn lead_most(b: &[u8], values: usize) -> Option<(Self, usize)> {
        let mut parser = Parser {
            b,
            pos: 0,
            left: values,
        };
        let value = parser.value(0)?;
        parser.space();
        Some((value, parser.pos))
    }
    /// With a space after each comma and colon, as models read it in the templates of their publishers.
    pub fn spaced(&self) -> String {
        let mut s = String::new();
        // Writing to a string cannot fail.
        let _ = self.write(&mut s, " ");
        s
    }
    fn write(&self, f: &mut impl Write, gap: &str) -> fmt::Result {
        match self {
            Self::Null => f.write_str("null"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Text(s) => quote(s, f),
            Self::Number(s) => f.write_str(s),
            Self::Array(a) => {
                f.write_char('[')?;
                for (i, v) in a.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",{gap}")?;
                    }
                    v.write(f, gap)?;
                }
                f.write_char(']')
            }
            Self::Object(m) => {
                f.write_char('{')?;
                for (i, (k, v)) in m.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",{gap}")?;
                    }
                    quote(k, f)?;
                    write!(f, ":{gap}")?;
                    v.write(f, gap)?;
                }
                f.write_char('}')
            }
        }
    }
}
impl From<String> for J {
    fn from(s: String) -> Self {
        Self::Text(s)
    }
}
impl From<&str> for J {
    fn from(s: &str) -> Self {
        Self::Text(s.to_owned())
    }
}
impl From<Vec<J>> for J {
    fn from(v: Vec<J>) -> Self {
        Self::Array(v)
    }
}
impl From<bool> for J {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
macro_rules! numbers{($($t:ty),*)=>{$(impl From<$t> for J{fn from(x:$t)->Self{Self::Number(x.to_string())}})*};}
numbers!(u32, u64, usize, i32);
macro_rules! obj{($($k:literal=>$v:expr),*$(,)?)=>{J::Object(vec![$(($k.to_owned(),J::from($v))),*])};}
pub(super) use obj;
fn quote(s: &str, f: &mut impl Write) -> fmt::Result {
    f.write_char('"')?;
    for c in s.chars() {
        match c {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            '\u{8}' => f.write_str("\\b")?,
            '\u{c}' => f.write_str("\\f")?,
            c if c < ' ' => write!(f, "\\u{:04x}", c as u32)?,
            c => f.write_char(c)?,
        }
    }
    f.write_char('"')
}
impl fmt::Display for J {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(f, "")
    }
}
struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
    left: usize,
}
impl Parser<'_> {
    fn peek(&self) -> u8 {
        self.b.get(self.pos).copied().unwrap_or(0)
    }
    fn eat(&mut self, b: u8) -> bool {
        if self.peek() == b {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn space(&mut self) {
        while matches!(self.peek(), b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }
    fn hex(&mut self) -> Option<u32> {
        let mut v = 0;
        for _ in 0..4 {
            v = v * 16 + (self.peek() as char).to_digit(16)?;
            self.pos += 1;
        }
        Some(v)
    }
    fn string(&mut self) -> Option<String> {
        self.eat(b'"').then_some(())?;
        let mut s = String::new();
        loop {
            let start = self.pos;
            while !matches!(self.peek(), 0..=31 | b'"' | b'\\') {
                self.pos += 1;
            }
            s.push_str(std::str::from_utf8(&self.b[start..self.pos]).ok()?);
            if self.eat(b'"') {
                return Some(s);
            }
            self.eat(b'\\').then_some(())?;
            let c = self.peek();
            self.pos += 1;
            s.push(match c {
                b'"' | b'/' | b'\\' => c as char,
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => {
                    let mut v = self.hex()?;
                    if (0xd800..=0xdbff).contains(&v) {
                        (self.eat(b'\\') && self.eat(b'u')).then_some(())?;
                        let w = self.hex()?;
                        (0xdc00..=0xdfff).contains(&w).then_some(())?;
                        v = 65536 + ((v - 0xd800) << 10) + (w - 0xdc00);
                    }
                    char::from_u32(v)?
                }
                _ => return None,
            });
        }
    }
    fn digits(&mut self) -> Option<()> {
        let p = self.pos;
        while self.peek().is_ascii_digit() {
            self.pos += 1;
        }
        (p < self.pos).then_some(())
    }
    fn value(&mut self, depth: usize) -> Option<J> {
        if depth > 64 {
            return None;
        }
        self.left = self.left.checked_sub(1)?;
        self.space();
        if self.eat(b'{') {
            let mut m = vec![];
            self.space();
            if !self.eat(b'}') {
                loop {
                    self.space();
                    let k = self.string()?;
                    self.space();
                    self.eat(b':').then_some(())?;
                    m.push((k, self.value(depth + 1)?));
                    self.space();
                    if self.eat(b'}') {
                        break;
                    }
                    self.eat(b',').then_some(())?;
                }
            }
            let mut keys: Vec<&str> = m.iter().map(|f| f.0.as_str()).collect();
            keys.sort_unstable();
            return keys.windows(2).all(|k| k[0] != k[1]).then_some(J::Object(m));
        }
        if self.eat(b'[') {
            let mut a = vec![];
            self.space();
            if !self.eat(b']') {
                loop {
                    a.push(self.value(depth + 1)?);
                    self.space();
                    if self.eat(b']') {
                        break;
                    }
                    self.eat(b',').then_some(())?;
                }
            }
            return Some(J::Array(a));
        }
        if self.peek() == b'"' {
            return self.string().map(J::Text);
        }
        for (s, v) in [
            ("null", J::Null),
            ("true", J::Bool(true)),
            ("false", J::Bool(false)),
        ] {
            if self.b[self.pos..].starts_with(s.as_bytes()) {
                self.pos += s.len();
                return Some(v);
            }
        }
        let start = self.pos;
        self.eat(b'-');
        if !self.eat(b'0') {
            self.digits()?;
        }
        if self.eat(b'.') {
            self.digits()?;
        }
        if self.eat(b'e') || self.eat(b'E') {
            if !self.eat(b'-') {
                self.eat(b'+');
            }
            self.digits()?;
        }
        let n = std::str::from_utf8(&self.b[start..self.pos]).ok()?;
        Some(J::Number(n.to_owned()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let j = J::parse(br#"{"a":[true,null,"\uD83D\uDC08\n",-1.27e+2]}"#).unwrap();
        assert_eq!(J::parse(j.to_string().as_bytes()), Some(j));
        let j = J::parse(br#"{"z":[1,"\f"],"a":{"y":2.50,"b":{}}}"#).unwrap();
        assert_eq!(j.to_string(), r#"{"z":[1,"\f"],"a":{"y":2.50,"b":{}}}"#);
        assert_eq!(j.spaced(), r#"{"z": [1, "\f"], "a": {"y": 2.50, "b": {}}}"#);
        assert_eq!(J::lead(b"{} x"), Some((J::Object(vec![]), 3)));
        for bad in [
            r#"{"a":1,"a":2}"#,
            "[0,]",
            "01",
            "true false",
            "1.",
            "1e",
            r#""\ud800""#,
            "[",
            "\"",
        ] {
            assert!(J::parse(bad.as_bytes()).is_none());
        }
        assert!(J::parse(&[b'['; 90]).is_none());
    }
}
/// The types that a schema allows. None if it does not say.
fn types(schema: &J) -> Option<Vec<&str>> {
    match schema.get("type") {
        J::Text(t) => return Some(vec![t]),
        J::Array(all) => return Some(all.iter().filter_map(J::text).collect()),
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let J::Array(all) = schema.get(key) {
            // One choice that says nothing allows everything.
            return Some(all.iter().map(types).collect::<Option<Vec<_>>>()?.concat());
        }
    }
    if let J::Array(all) = schema.get("enum") {
        return Some(all.iter().map(kind).collect());
    }
    let has = |key| !schema.get(key).null();
    has("properties").then(|| vec!["object"]).or_else(|| has("items").then(|| vec!["array"]))
}
fn kind(value: &J) -> &'static str {
    match value {
        J::Null => "null",
        J::Bool(_) => "boolean",
        J::Number(_) => "number",
        J::Text(_) => "string",
        J::Array(_) => "array",
        J::Object(_) => "object",
    }
}
/// A value written as plain text, as the type that its schema wants. What does not fit stays text, for the client to
/// judge.
pub(crate) fn typed(text: &str, schema: &J) -> J {
    let plain = || J::Text(text.into());
    let Some(value) = J::parse(text.as_bytes()) else {
        return plain();
    };
    let Some(types) = types(schema) else {
        return value;
    };
    let (kind, may) = (kind(&value), |t: &str| types.contains(&t));
    // Where texts are allowed, `12` and `true` are texts.
    if may("string") && matches!(kind, "boolean" | "number" | "string") {
        return plain();
    }
    if kind == "number" && !may("number") && may("integer") {
        // 5.0 is an integer too.
        let whole = value.number::<i64>().or_else(|| {
            value.number::<f64>().filter(|v| v.fract() == 0. && v.abs() < 9e15).map(|v| v as i64)
        });
        return whole.map_or_else(plain, |v| J::Number(v.to_string()));
    }
    if may(kind) { value } else { plain() }
}

