//! Small things with no home: the JSON a safetensors header is made of,
//! .npy files for the parity checks, byte casts.

use std::collections::BTreeMap;
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    /// Which of the two is not kept: nothing here reads one.
    Bool,
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}
impl Json {
    pub fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(k),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn nums(&self) -> Option<Vec<u64>> {
        match self {
            Json::Arr(a) => a.iter().map(|v| if let Json::Num(n) = v { Some(*n as u64) } else { None }).collect(),
            _ => None,
        }
    }
}

pub fn json(text: &[u8]) -> Result<Json, String> {
    let mut p = P { s: text, i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() {
        return Err(format!("json: text after the end at byte {}", p.i));
    }
    Ok(v)
}
struct P<'a> {
    s: &'a [u8],
    i: usize,
}
impl P<'_> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn err<T>(&self, what: &str) -> Result<T, String> {
        Err(format!("json: {what} at byte {}", self.i))
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            self.err(&format!("expected '{}'", c as char))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let mut m = BTreeMap::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(m));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.eat(b':')?;
                    m.insert(k, self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(m));
                        }
                        _ => return self.err("expected ',' or '}'"),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Arr(a));
                }
                loop {
                    a.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(a));
                        }
                        _ => return self.err("expected ',' or ']'"),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(Json::Bool)
            }
            Some(b'f') if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(Json::Bool)
            }
            Some(b'n') if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(Json::Null)
            }
            Some(_) => {
                let a = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') {
                    self.i += 1;
                }
                match std::str::from_utf8(&self.s[a..self.i]).ok().and_then(|t| t.parse::<f64>().ok()) {
                    Some(n) => Ok(Json::Num(n)),
                    None => self.err("not a value"),
                }
            }
            None => self.err("ended early"),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        if self.s.get(self.i) != Some(&b'"') {
            return self.err("expected a string");
        }
        self.i += 1;
        let mut out = Vec::new();
        loop {
            match self.s.get(self.i) {
                None => return self.err("string not closed"),
                Some(b'"') => {
                    self.i += 1;
                    return String::from_utf8(out).or_else(|_| self.err("string is not UTF-8"));
                }
                Some(b'\\') => {
                    let c = *self.s.get(self.i + 1).ok_or("json: ended early")?;
                    self.i += 2;
                    match c {
                        b'n' => out.push(b'\n'),
                        b't' => out.push(b'\t'),
                        b'r' => out.push(b'\r'),
                        b'u' => {
                            let hex = self.s.get(self.i..self.i + 4).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u32::from_str_radix(h, 16).ok());
                            let Some(cp) = hex else { return self.err("bad \\u escape") };
                            self.i += 4;
                            let mut b = [0u8; 4];
                            out.extend_from_slice(char::from_u32(cp).unwrap_or('?').encode_utf8(&mut b).as_bytes());
                        }
                        other => out.push(other),
                    }
                }
                Some(c) => {
                    out.push(*c);
                    self.i += 1;
                }
            }
        }
    }
}

/// A float32 .npy file: its shape and its values.
pub fn npy(path: &std::path::Path) -> Result<(Vec<usize>, Vec<f32>), String> {
    let mut raw = Vec::new();
    std::fs::File::open(path).and_then(|mut f| f.read_to_end(&mut raw)).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: not a float32 .npy file", path.display());
    if raw.len() < 12 || &raw[..6] != b"\x93NUMPY" {
        return Err(bad());
    }
    let (hlen, start) = if raw[6] == 1 { (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10) } else { (u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize, 12) };
    let head = std::str::from_utf8(raw.get(start..start + hlen).ok_or_else(bad)?).map_err(|_| bad())?;
    if !head.contains("'<f4'") || head.contains("'fortran_order': True") {
        return Err(bad());
    }
    let a = head.find("'shape': (").ok_or_else(bad)? + 10;
    let b = a + head[a..].find(')').ok_or_else(bad)?;
    let shape: Vec<usize> = head[a..b].split(',').filter_map(|t| t.trim().parse().ok()).collect();
    let n: usize = shape.iter().product();
    let body = raw.get(start + hlen..start + hlen + n * 4).ok_or_else(bad)?;
    Ok((shape, body.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
}

/// The bytes of a slice of plain numbers.
pub fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_safetensors_style_header_parses() {
        let j = json(br#"{"__metadata__":{"format":"pt"},"a.b":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]}}"#).unwrap();
        let t = j.get("a.b").unwrap();
        assert_eq!(t.get("dtype").unwrap().str(), Some("F32"));
        assert_eq!(t.get("shape").unwrap().nums(), Some(vec![2, 3]));
        assert_eq!(t.get("data_offsets").unwrap().nums(), Some(vec![0, 24]));
    }

    #[test]
    fn broken_json_is_refused_not_panicked_on() {
        for bad in ["", "{", "{\"a\":}", "[1,", "\"abc", "{\"a\":1}x", "\\u12"] {
            assert!(json(bad.as_bytes()).is_err(), "{bad}");
        }
    }
}

/// One line of progress. Everything that is not the answer goes to stderr.
pub fn say(msg: &str) {
    if !HUSHED.load(Ordering::Relaxed) {
        eprintln!("[vloopmap] {msg}");
    }
}

static HUSHED: AtomicBool = AtomicBool::new(false);

/// While one of these is held, `say` says nothing.
pub struct Hush;
impl Hush {
    pub fn new() -> Hush {
        HUSHED.store(true, Ordering::Relaxed);
        Hush
    }
}
impl Drop for Hush {
    fn drop(&mut self) {
        HUSHED.store(false, Ordering::Relaxed);
    }
}

/// Room for `n` more, or a sentence instead of an abort when RAM is short.
pub fn reserve<T>(v: &mut Vec<T>, n: usize, what: &str) -> Result<(), String> {
    v.try_reserve_exact(n).map_err(|_| format!("not enough RAM for {what} ({n} items of {} bytes)", std::mem::size_of::<T>()))
}
