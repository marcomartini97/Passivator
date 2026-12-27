//! Flame graphs as SVG files that need nothing else: a frame is as wide as its time, what it is made of stands on top of
//! it. A pointer over a frame shows its numbers, a click widens it, and a click on the lowest one goes back.
use std::fmt::Write;

/// What the time of a frame went to, for its color.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Group,
    Work,
    Copy,
    Wait,
    Idle,
}
#[derive(Clone, Debug)]
pub struct Frame {
    name: String,
    tone: Tone,
    count: u64,
    seconds: f64,
    inside: Vec<Frame>,
}

const WIDTH: f64 = 1200.;
const ROW: f64 = 20.;
/// Above the frames, for the title and the legend.
const HEAD: f64 = 58.;
/// About the width of a letter.
const LETTER: f64 = 6.7;

impl Frame {
    pub fn new(name: &str) -> Self {
        Self { name: name.into(), tone: Tone::Group, count: 0, seconds: 0., inside: vec![] }
    }
    pub fn seconds(&self) -> f64 {
        self.seconds
    }
    /// Adds time to the frame at the end of `path`, and so to all below it. Frames of the same path are one.
    pub fn add(&mut self, path: &[&str], tone: Tone, count: u64, seconds: f64) {
        // Clocks of two devices may disagree a little. A frame cannot take less than nothing.
        let seconds = if seconds.is_finite() { seconds.max(0.) } else { 0. };
        self.seconds += seconds;
        let Some((&name, rest)) = path.split_first() else {
            self.count += count;
            self.tone = tone;
            return;
        };
        let at = self.inside.iter().position(|f| f.name == name).unwrap_or_else(|| {
            self.inside.push(Self::new(name));
            self.inside.len() - 1
        });
        self.inside[at].add(rest, tone, count, seconds);
    }
    fn depth(&self) -> usize {
        1 + self.inside.iter().map(Self::depth).max().unwrap_or(0)
    }
    fn color(&self) -> String {
        // The same name has the same color everywhere.
        let shade = self.name.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b.into()));
        match self.tone {
            Tone::Group => format!("hsl({} 75% 72%)", 38 + shade % 14),
            Tone::Work => format!("hsl({} 85% {}%)", 8 + shade % 26, 62 + shade / 32 % 8),
            Tone::Copy => "hsl(205 65% 70%)".into(),
            Tone::Wait => "hsl(275 45% 76%)".into(),
            Tone::Idle => "hsl(0 0% 80%)".into(),
        }
    }
    /// `from` and the width are shares of the whole.
    fn draw(&self, out: &mut String, whole: f64, below: f64, from: f64, level: usize, height: f64) {
        let share = self.seconds / whole;
        let (x, wide, y) = (from * WIDTH, share * WIDTH, height - ROW * (level + 1) as f64);
        let mut about = format!("{}: {:.2} ms, {:.1}% of all", self.name, 1e3 * self.seconds, 100. * share);
        if level > 1 && below > 0. {
            let _ = write!(about, ", {:.1}% of what is below it", 100. * self.seconds / below);
        }
        if self.count > 0 {
            let _ = write!(about, ", {} times {:.1} us", self.count, 1e6 * self.seconds / self.count as f64);
        }
        let (about, name) = (escape(&about), escape(&self.name));
        let _ = writeln!(
            out,
            r#"<g data-x="{from:.8}" data-w="{share:.8}" data-l="{level}" data-n="{name}"><title>{about}</title><rect x="{x:.2}" y="{y}" width="{wide:.2}" height="{}" fill="{}"/><text x="{:.2}" y="{}">{}</text></g>"#,
            ROW - 1., self.color(), x + 4., y + 14., escape(&fitting(&self.name, wide))
        );
        let mut inside: Vec<_> = self.inside.iter().filter(|f| f.seconds > 0.).collect();
        inside.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
        let mut from = from;
        for f in inside {
            f.draw(out, whole, self.seconds, from, level + 1, height);
            from += f.seconds / whole;
        }
    }
    /// The graph. `note` stands below the title.
    pub fn svg(&self, note: &str) -> String {
        let height = HEAD + ROW * self.depth() as f64 + 4.;
        let mut out = String::new();
        let _ = write!(
            out,
            r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" font-family="sans-serif" font-size="12">
<style>g{{cursor:pointer}}g:hover rect{{stroke:#000}}text{{pointer-events:none;fill:#111}}.below{{opacity:.55}}</style>
<rect width="100%" height="100%" fill="#fff"/>
<text x="4" y="18" font-size="15">{}</text>
<text x="4" y="35">{}</text>
"##,
            escape(&self.name), escape(note)
        );
        let mut x = 4.;
        for (tone, what) in [(Tone::Work, "kernel"), (Tone::Copy, "copy"), (Tone::Wait, "wait"), (Tone::Idle, "GPU idle")] {
            let _ = writeln!(out, r#"<rect x="{x}" y="42" width="10" height="10" fill="{}"/><text x="{}" y="51">{what}</text>"#, Self { tone, ..Self::new("") }.color(), x + 14.);
            x += 30. + LETTER * what.len() as f64;
        }
        if self.seconds > 0. {
            self.draw(&mut out, self.seconds, 0., 0., 0, height - 4.);
        }
        let _ = write!(out, "<script><![CDATA[{}]]></script>\n</svg>\n", SCRIPT.replace("WIDTH", &WIDTH.to_string()).replace("LETTER", &LETTER.to_string()));
        out
    }
}
/// Widens the frame that is clicked, with what is on top of it. Frames below it fill the width.
const SCRIPT: &str = r#"
const all = [...document.querySelectorAll('g')].map(g => ({g, x: +g.dataset.x, w: +g.dataset.w, l: +g.dataset.l, n: g.dataset.n}));
for (const to of all) to.g.addEventListener('click', () => {
  for (const f of all) {
    const below = f.l < to.l && f.x <= to.x + 1e-7 && f.x + f.w >= to.x + to.w - 1e-7;
    const above = f.l >= to.l && f.x >= to.x - 1e-7 && f.x + f.w <= to.x + to.w + 1e-7;
    f.g.style.display = below || above ? '' : 'none';
    f.g.classList.toggle('below', below);
    const x = below ? 0 : (f.x - to.x) / to.w * WIDTH, w = below ? WIDTH : f.w / to.w * WIDTH;
    const [rect, text] = [f.g.querySelector('rect'), f.g.querySelector('text')];
    rect.setAttribute('x', x); rect.setAttribute('width', w); text.setAttribute('x', x + 4);
    const fit = Math.floor((w - 6) / LETTER);
    text.textContent = f.n.length <= fit ? f.n : fit < 4 ? '' : f.n.slice(0, fit - 1) + '…';
  }
});
"#;
/// As much of `name` as `wide` has room for.
fn fitting(name: &str, wide: f64) -> String {
    let fit = ((wide - 6.) / LETTER).max(0.) as usize;
    match name.chars().count() {
        n if n <= fit => name.into(),
        _ if fit < 4 => String::new(),
        _ => name.chars().take(fit - 1).chain(['…']).collect(),
    }
}
fn escape(text: &str) -> String {
    text.chars().fold(String::new(), |mut out, c| {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Level, start and width of every frame.
    fn frames(svg: &str) -> Vec<(usize, f64, f64)> {
        let value = |line: &str, key: &str| line.split_once(&format!("{key}=\"")).unwrap().1.split_once('"').unwrap().0.parse::<f64>().unwrap();
        svg.lines().filter(|l| l.starts_with("<g ")).map(|l| (value(l, "data-l") as usize, value(l, "data-x"), value(l, "data-w"))).collect()
    }
    #[test]
    fn times_add_up_and_frames_stand_on_their_group() {
        let mut all = Frame::new("bench");
        all.add(&["reading", "experts", "product"], Tone::Work, 2, 3.);
        all.add(&["reading", "experts", "product"], Tone::Work, 1, 1.);
        all.add(&["reading", "experts", "nothing queued"], Tone::Idle, 5, 2.);
        all.add(&["reading", "output"], Tone::Work, 1, 2.);
        all.add(&["writing", "experts", "product"], Tone::Work, 1, 2.);
        assert_eq!((all.seconds(), all.depth()), (10., 4));
        assert_eq!((all.inside[0].inside[0].inside[0].seconds, all.inside[0].inside[0].inside[0].count), (4., 3));
        let drawn = frames(&all.svg("note"));
        assert_eq!(drawn.len(), 9);
        for level in 1..4 {
            for &(l, x, w) in drawn.iter().filter(|f| f.0 == level) {
                assert!(drawn.iter().any(|b| b.0 == l - 1 && b.1 <= x + 1e-6 && b.1 + b.2 >= x + w - 1e-6));
            }
            let mut row: Vec<_> = drawn.iter().filter(|f| f.0 == level).collect();
            row.sort_by(|a, b| a.1.total_cmp(&b.1));
            assert!(row.windows(2).all(|f| f[0].1 + f[0].2 <= f[1].1 + 1e-6));
        }
    }
    #[test]
    fn odd_input_still_makes_a_file() {
        assert!(frames(&Frame::new("empty").svg("")).is_empty());
        let mut all = Frame::new("a <b> & \"c\"");
        all.add(&["x\n"], Tone::Copy, 0, 1.);
        all.add(&["less than nothing"], Tone::Idle, 1, -1.);
        all.add(&["no number"], Tone::Idle, 1, f64::NAN);
        let svg = all.svg("<note>");
        assert!(svg.contains("a &lt;b&gt; &amp; &quot;c&quot;") && svg.contains("&lt;note&gt;") && !svg.contains("NaN"));
        assert_eq!(frames(&svg).len(), 2);
        assert_eq!(fitting("product", 34.), "pro…");
    }
}
