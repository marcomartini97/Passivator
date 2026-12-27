//! Isolated three-digit groups and CJK runs.
use crate::tokenizer::{Class, Tokenizer, run};
use std::{io, path::Path};

pub(in crate::models) fn open(path: &Path) -> io::Result<Tokenizer> {
    Tokenizer::from_tokenizer_json(
        path,
        super::VOCAB as usize,
        120000,
        &[
            (120000, "<｜hy_start:opensource｜>"),
            (120025, "<｜hy_end:opensource｜>"),
            (120120, "<｜hy_image▁pad:opensource｜>"),
        ],
        piece,
    )
}
pub(crate) fn piece(s: &str, first: char) -> usize {
    let cjk = |c| matches!(c,'一'..='龥'|'぀'..='ヿ');
    if first.is_numeric() {
        return s
            .chars()
            .take(3)
            .take_while(|c| c.is_numeric())
            .map(char::len_utf8)
            .sum();
    }
    if cjk(first) {
        return run(s, 0, cjk);
    }
    let next = s[first.len_utf8()..].chars().next();
    let letter = |c| {
        !cjk(c)
            && matches!(
                Class::of(c),
                Class::Capital | Class::Small | Class::Plain | Class::Accent
            )
    };
    let line = |c| matches!(c, '\n' | '\r');
    if first.is_ascii_punctuation() && next.is_some_and(|c| c.is_ascii_alphabetic()) {
        return run(s, 1, |c| c.is_ascii_alphabetic());
    }
    if letter(first) {
        return run(s, 0, letter);
    }
    if first.is_whitespace() && !line(first) && next.is_some_and(letter) {
        return run(s, first.len_utf8(), letter);
    }
    let symbol = |c| !cjk(c) && Class::of(c) == Class::Symbol;
    if symbol(first) || first == ' ' && next.is_some_and(symbol) {
        return run(s, run(s, first.len_utf8(), symbol), line);
    }
    let end = run(s, 0, char::is_whitespace);
    if let Some(i) = s[..end].rfind(line) {
        return i + 1;
    }
    if end < s.len() && !s[end..].starts_with(|c: char| c.is_numeric() || cjk(c)) {
        if let Some((i, _)) = s[..end].char_indices().next_back()
            && i > 0
        {
            return i;
        }
    }
    end.max(first.len_utf8())
}

#[test]
fn groups() {
    let mut s = "é12345你好ABC!test  京";
    for want in ["é", "123", "45", "你好", "ABC", "!test", "  ", "京"] {
        let n = piece(s, s.chars().next().unwrap());
        assert_eq!(&s[..n], want);
        s = &s[n..]
    }
}
