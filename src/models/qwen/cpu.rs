//! The one text that the CPU runs of the Qwen family. The marks are at the end of the system prompt and of the prompt:
//! templates strip a reply's reasoning or trailing spaces, so the next turn often goes back to one of them.

/// Floats that a layer keeps between tokens, by what a token does to them.
#[derive(Clone, Debug, PartialEq)]
pub enum Buffer {
    /// Every token appends, so an earlier state is a prefix.
    Growing(Vec<f32>),
    /// Every token overwrites it, so an earlier state has to be copied.
    Fixed(Vec<f32>),
}

/// An earlier state of a `Buffer`.
enum Past {
    Length(usize),
    Copy(Vec<f32>),
}

impl Buffer {
    fn past(&self) -> Past {
        match self {
            Self::Growing(rows) => Past::Length(rows.len()),
            Self::Fixed(values) => Past::Copy(values.clone()),
        }
    }
    fn rewind(&mut self, past: &Past) {
        match (self, past) {
            (Self::Growing(rows), Past::Length(n)) => rows.truncate(*n),
            (Self::Fixed(values), Past::Copy(old)) => values.copy_from_slice(old),
            _ => panic!("the past of another buffer"),
        }
    }
}

/// What a layer remembers of the text so far.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerState {
    pub buffers: Vec<Buffer>,
}

impl LayerState {
    /// Keys, values, and the keys of the sparse index.
    pub fn attention() -> Self {
        Self {
            buffers: vec![Buffer::Growing(vec![]); 3],
        }
    }
    /// Gated DeltaNet: `inputs` floats for the past of the causal convolution, and `matrix` for the recurrent state.
    pub fn delta(inputs: usize, matrix: usize) -> Self {
        Self {
            buffers: [inputs, matrix].map(|n| Buffer::Fixed(vec![0.0; n])).into(),
        }
    }
    fn past(&self) -> LayerPast {
        LayerPast(self.buffers.iter().map(Buffer::past).collect())
    }
    fn rewind(&mut self, past: &LayerPast) {
        for (buffer, past) in self.buffers.iter_mut().zip(&past.0) {
            buffer.rewind(past);
        }
    }
}

/// An earlier state of a layer.
struct LayerPast(Vec<Past>);

impl LayerPast {
    /// Floats it holds a copy of.
    fn copied(&self) -> usize {
        self.0
            .iter()
            .map(|past| match past {
                Past::Length(_) => 0,
                Past::Copy(old) => old.len(),
            })
            .sum()
    }
}

struct Mark {
    len: usize,
    position: i32,
    layers: Vec<LayerPast>,
    logits: Option<Vec<f32>>,
}
impl Mark {
    fn bytes(&self) -> usize {
        let layers: usize = self.layers.iter().map(LayerPast::copied).sum();
        4 * (layers + self.logits.as_ref().map_or(0, Vec::len))
    }
}

pub struct Text {
    toks: Vec<u32>,
    /// The next M-RoPE position, which an image prompt's differs from the token count.
    pub position: i32,
    pub layers: Vec<LayerState>,
    /// Before any token.
    start: Vec<LayerPast>,
    marks: Vec<Mark>,
    budget: usize,
    owner: Option<u64>,
}

impl Text {
    /// `layers`: the state before any token. `budget`: bytes for the marks; 0 reads every prompt from the start.
    pub fn new(layers: Vec<LayerState>, budget: usize) -> Self {
        Self {
            toks: vec![],
            position: 0,
            start: layers.iter().map(LayerState::past).collect(),
            layers,
            marks: vec![],
            budget,
            owner: None,
        }
    }

    pub fn toks(&self) -> &[u32] {
        &self.toks
    }

    pub fn clear(&mut self) {
        self.toks.clear();
        self.marks.clear();
        self.position = 0;
        for (layer, past) in self.layers.iter_mut().zip(&self.start) {
            layer.rewind(past);
        }
    }

    /// Goes back to the longest state `ids` continues, whose length it returns; with the logits when that is all of it.
    /// One client never continues the text of another.
    pub fn open(&mut self, owner: u64, ids: &[u32]) -> (usize, Option<Vec<f32>>) {
        if self.owner.replace(owner) != Some(owner) {
            self.clear();
        }
        // The text itself, when there is something left to read after it.
        if ids.len() > self.toks.len() && ids.starts_with(&self.toks) {
            return (self.toks.len(), None);
        }
        let fits = |m: &Mark| {
            ids.len() >= m.len
                && ids[..m.len] == self.toks[..m.len]
                && (ids.len() > m.len || m.logits.is_some())
        };
        let Some(i) = self.marks.iter().rposition(fits) else {
            self.clear();
            return (0, None);
        };
        self.marks.truncate(i + 1);
        let m = &self.marks[i];
        self.toks.truncate(m.len);
        self.position = m.position;
        for (layer, past) in self.layers.iter_mut().zip(&m.layers) {
            layer.rewind(past);
        }
        (m.len, m.logits.clone().filter(|_| ids.len() == m.len))
    }

    /// Tokens the model has read, including any forced thinking delimiters.
    pub fn fed(&mut self, toks: &[u32]) {
        self.toks.extend_from_slice(toks);
    }

    /// Remembers this state, with the logits after it. The oldest marks go when the budget is used up.
    pub fn mark(&mut self, logits: Option<&[f32]>) {
        let layers = self.layers.iter().map(LayerState::past).collect();
        let m = Mark {
            len: self.toks.len(),
            position: self.position,
            layers,
            logits: logits.map(<[f32]>::to_vec),
        };
        if self.budget == 0 || m.bytes() > self.budget {
            return;
        }
        self.marks.retain(|x| x.len < m.len);
        self.marks.push(m);
        while self.marks.iter().map(Mark::bytes).sum::<usize>() > self.budget {
            self.marks.remove(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(budget: usize) -> Text {
        Text::new(
            vec![LayerState::delta(1, 2), LayerState::attention()],
            budget,
        )
    }
    fn read(t: &mut Text, ids: &[u32]) {
        for &id in ids {
            t.fed(&[id]);
            t.position += 1;
            // The state depends on every token so far.
            for buffer in t.layers.iter_mut().flat_map(|l| &mut l.buffers) {
                match buffer {
                    Buffer::Growing(rows) => rows.extend([id as f32; 2]),
                    Buffer::Fixed(values) => values.iter_mut().for_each(|v| *v = *v * 3.0 + id as f32),
                }
            }
        }
    }
    fn is_fresh(t: &Text, ids: &[u32]) {
        let mut f = text(0);
        read(&mut f, ids);
        assert_eq!(
            (&t.toks, t.position, &t.layers),
            (&f.toks, f.position, &f.layers)
        );
    }

    #[test]
    fn a_text_goes_back_to_its_marks_for_the_same_client() {
        let mut t = text(1 << 20);
        assert_eq!(t.open(14, &[1, 2, 3, 4]), (0, None));
        read(&mut t, &[1, 2]);
        t.mark(None);
        read(&mut t, &[3, 4]);
        t.mark(Some(&[0.25]));
        read(&mut t, &[5, 6]);
        assert_eq!(t.open(14, &[1, 2, 3, 4, 5, 6, 7]), (6, None));
        assert_eq!(t.open(14, &[1, 2, 3, 4, 5, 9]), (4, None));
        is_fresh(&t, &[1, 2, 3, 4]);
        assert_eq!(t.open(14, &[1, 2, 3, 4]), (4, Some(vec![0.25])));
        assert_eq!(t.open(14, &[1, 2, 9]), (2, None));
        is_fresh(&t, &[1, 2]);
        // That mark has no logits, so the same tokens are read again.
        assert_eq!(t.open(14, &[1, 2]), (0, None));
        read(&mut t, &[1, 2]);
        assert_eq!(t.open(27, &[1, 2, 3, 4, 5]), (0, None));
        is_fresh(&t, &[]);
        assert_eq!(
            t.open(14, &[1, 2, 3]),
            (0, None),
            "the first client's text is gone"
        );
    }

    #[test]
    fn marks_stay_in_their_budget() {
        // A mark takes three floats.
        let mut t = text(24);
        t.open(1, &[1]);
        for id in 1..=3 {
            read(&mut t, &[id]);
            t.mark(None);
        }
        assert_eq!(t.marks.iter().map(|m| m.len).collect::<Vec<_>>(), [2, 3]);
        let mut t = text(0);
        t.open(1, &[1]);
        read(&mut t, &[1, 2]);
        t.mark(Some(&[1.0]));
        assert_eq!(t.open(1, &[1, 2]), (0, None));
    }
}
