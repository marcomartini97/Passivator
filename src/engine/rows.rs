//! Shapes that the host and device versions of a row operation share.

/// Which rows of a pass belong to one sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub at: u32,
    pub rows: u32,
}

/// A gated DeltaProduct layer: heads, key and value width, and Householder steps a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaShape {
    pub heads: u32,
    pub keys: u32,
    pub values: u32,
    pub steps: u32,
}
impl DeltaShape {
    /// Whether the kernels can do it.
    pub fn fits(&self) -> bool {
        (1..=256).contains(&self.values) && self.steps > 0
    }
}

/// An image in a text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Area {
    /// Its first token, and how many it has.
    pub at: u32,
    pub tokens: u32,
    /// Its rows and columns, if the model counts them. Then the text goes on behind the longer side, and not behind the
    /// tokens.
    pub grid: Option<(u32, u32)>,
    /// Another number for another image.
    pub hash: u64,
}
/// Where the tokens of a text are: in time, and down and across an image. For words all three are the same.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Places(std::rc::Rc<Vec<Area>>);
impl Places {
    pub fn areas(&self) -> &[Area] {
        &self.0
    }
    /// Images come in the order of the text.
    pub fn add(&mut self, a: Area) {
        std::rc::Rc::make_mut(&mut self.0).push(a);
    }
    /// Forgets the images from token `tokens` on.
    pub fn cut(&mut self, tokens: u32) {
        if self.0.last().is_some_and(|a| a.at >= tokens) {
            std::rc::Rc::make_mut(&mut self.0).retain(|a| a.at < tokens);
        }
    }
    pub fn of(&self, token: u32) -> [u32; 3] {
        let mut saved = 0;
        for a in self.0.iter().take_while(|a| a.at <= token) {
            let Some((down, across)) = a.grid else { continue };
            let i = token - a.at;
            if i < a.tokens {
                let start = a.at - saved;
                return [start, start + i / across, start + i % across];
            }
            saved += a.tokens - down.max(across);
        }
        [token - saved; 3]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_goes_on_behind_the_longer_side_of_an_image() {
        let mut p = Places::default();
        assert_eq!(p.of(7), [7; 3]);
        p.add(Area { at: 2, tokens: 6, grid: Some((2, 3)), hash: 1 });
        p.add(Area { at: 9, tokens: 5, grid: None, hash: 2 });
        p.add(Area { at: 14, tokens: 2, grid: Some((2, 1)), hash: 3 });
        let all: Vec<_> = (0..18).map(|t| p.of(t)).collect();
        assert_eq!(all[..9], [[0; 3], [1; 3], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5; 3]]);
        assert_eq!(all[9..], [[6; 3], [7; 3], [8; 3], [9; 3], [10; 3], [11, 11, 11], [11, 12, 11], [13; 3], [14; 3]]);
        p.cut(9);
        assert_eq!((p.areas().len(), p.of(14)), (1, [11; 3]));
    }
}
