//! The panels in the shapes of the responsive mockups (`config-v2/responsivo`): the settings of
//! variant C in three, two or one column, the tracks and the information in one column on a
//! Tall or compact window, and the scrolling all of them share.
//!
//! A one-column panel shows one section at a time under a line of section names. A panel
//! taller than its room, between the header and the bar, scrolls: the rows past the window are
//! left out whole and the rows near a cut edge fade, row by row.

use super::data::{
    FolderContentUi, LanguageChoice, LooksPage, Notice, SettingsView, TrackItem, UiData, UiState,
    UpdateUi,
};
use super::draw::{Shape, TextStyle, rgba, white};
use super::layout::{
    Action, Class, DIM, DrawItem, EDGE, FAINT, FLOOR_PRIMARY, FLOOR_TARGET, FLOOR_TEXT, HitRect,
    Measure, Page, SOFT, baseline_in, choice_names, fit,
};
use super::text::{Msg, UiLang};
use crate::settings::Key;

/// Rows of a panel seen through a window of the screen, `top` to `bottom`. Each row is drawn
/// where it falls unscrolled and ended with [`Rows::end`]; [`Rows::show`] then moves them by the
/// scroll, leaves out whole each row whose top or baseline falls outside the window, and fades
/// the rows near a cut edge.
pub(super) struct Rows {
    top: f32,
    bottom: f32,
    scroll: f32,
    items: usize,
    hits: usize,
    rows: Vec<Row>,
}

struct Row {
    /// Where the row's draw items and click areas end.
    items: usize,
    hits: usize,
    top: f32,
    /// The baseline of the row's last line.
    baseline: f32,
    bottom: f32,
}

impl Rows {
    pub(super) fn new(p: &Page, top: f32, bottom: f32) -> Self {
        Self::new_scrolled(p, top, bottom, 0.0)
    }

    pub(super) fn new_scrolled(p: &Page, top: f32, bottom: f32, scroll: f32) -> Self {
        Rows {
            top,
            bottom,
            scroll: scroll.max(0.0),
            items: p.items.len(),
            hits: p.hits.len(),
            rows: Vec::new(),
        }
    }

    /// Hover check for an unscrolled `rect` inside this scrolling viewport: requires the cursor
    /// to sit inside `[self.top, self.bottom]` and maps it by `+self.scroll`.
    pub(super) fn hovered(&self, state: &UiState, rect: super::draw::Rect) -> bool {
        let dy = self.scroll.round();
        state.hover.is_some_and(|(hx, hy)| {
            hy >= self.top
                && hy <= self.bottom
                && HitRect {
                    rect,
                    action: Action::Inside,
                }
                .contains(hx, hy + dy)
        })
    }

    /// Ends the row drawn since the last one.
    pub(super) fn end(&mut self, p: &Page, top: f32, baseline: f32, bottom: f32) {
        self.rows.push(Row {
            items: p.items.len(),
            hits: p.hits.len(),
            top,
            baseline,
            bottom,
        });
    }

    /// Scrolls the rows by `scroll`, kept in range, between `left` and `right`. The window
    /// takes the clicks between the rows: [`Action::Scroll`] when the rows pass it, else
    /// [`Action::Inside`].
    pub(super) fn show(self, p: &mut Page, scroll: f32, left: f32, right: f32) {
        let end = self.rows.iter().map(|r| r.bottom).fold(self.top, f32::max);
        let room = self.bottom - self.top;
        let fade = p.f(48.0, 28.0);
        // The last row can always leave the fade.
        let max = if end - self.top > room + 0.5 {
            (end - self.top - room + fade).ceil()
        } else {
            0.0
        };
        let scroll = scroll.clamp(0.0, max).round();
        let window = p.rect(left, self.top, right, self.bottom);
        let action = if max > 0.0 {
            let max = max.min(f32::from(u16::MAX));
            Action::Scroll(max as u16, scroll.min(max) as u16)
        } else {
            Action::Inside
        };
        let items: Vec<DrawItem> = p.items.drain(self.items..).collect();
        let hits: Vec<HitRect> = p.hits.drain(self.hits..).collect();
        p.hits.push(HitRect {
            rect: window,
            action,
        });
        let dy = -scroll as i32;
        let (top, bottom) = (self.top.round() as i32, self.bottom.round() as i32);
        let target = (FLOOR_TARGET * p.density()).round() as i32;
        let (mut item, mut hit) = (0, 0);
        for row in &self.rows {
            let (row_items, row_hits) = (
                &items[item..row.items - self.items],
                &hits[hit..row.hits - self.hits],
            );
            (item, hit) = (row.items - self.items, row.hits - self.hits);
            let (row_top, baseline) = (row.top - scroll, row.baseline - scroll);
            let mut alpha: f32 = 1.0;
            if max > 0.0 {
                alpha = alpha.min((self.bottom - baseline) / fade);
                if scroll > 0.0 {
                    // Rows above are hidden: the top row dims as it nears the edge, whatever
                    // its height.
                    alpha = alpha.min(0.3 + (row_top - self.top) / fade);
                }
            }
            let alpha = alpha.clamp(0.0, 1.0);
            if row_top < self.top - 0.5 || baseline > self.bottom + 0.5 || alpha < 0.12 {
                continue;
            }
            p.items
                .extend(row_items.iter().map(|i| moved(i.clone(), dy, alpha)));
            for h in row_hits {
                // The click areas keep to the window: its edges border the header and the bar.
                let (y0, y1) = (
                    (h.rect.y + dy).max(top),
                    (h.rect.y + h.rect.h as i32 + dy).min(bottom),
                );
                // A row half under the fade answers once scrolled in, never on a sliver.
                if y1 - y0 >= target.min(h.rect.h as i32) {
                    p.hits.push(HitRect {
                        rect: super::draw::Rect {
                            y: y0,
                            h: (y1 - y0) as u32,
                            ..h.rect
                        },
                        action: h.action,
                    });
                }
            }
        }
        // Anything drawn after the last row stays as it is.
        p.items.extend(items[item..].iter().cloned());
        p.hits.extend(hits[hit..].iter().copied());
        if max > 0.0 {
            let content_h = (end - self.top).max(room + 1.0);
            let bar_w = (3.0 * p.density()).max(2.0);
            let thumb_h = (room * (room / content_h)).clamp(p.f(36.0, 24.0), room);
            let frac = (scroll / max).clamp(0.0, 1.0);
            let thumb_y = self.top + frac * (room - thumb_h);
            let thumb_x = (right - bar_w).round();
            p.shape(Shape::solid(
                p.rect(thumb_x, thumb_y, thumb_x + bar_w, thumb_y + thumb_h),
                bar_w / 2.0,
                white(0.28),
            ));
        }
    }
}

/// `color` with its alpha times `alpha`.
fn faded(color: u32, alpha: f32) -> u32 {
    let a = ((color >> 24) as f32 * alpha).round() as u32;
    (color & 0x00ff_ffff) | (a.min(255) << 24)
}

/// `item` moved down by `dy` pixels, its ink times `alpha`.
pub(super) fn moved(item: DrawItem, dy: i32, alpha: f32) -> DrawItem {
    match item {
        DrawItem::Layer(_) => item,
        DrawItem::Shape(mut s) => {
            s.rect.y += dy;
            s.color_a = faded(s.color_a, alpha);
            s.color_b = faded(s.color_b, alpha);
            DrawItem::Shape(s)
        }
        DrawItem::Text {
            mut style,
            text,
            x,
            baseline,
            tracking,
            shadow,
        } => {
            style.color = faded(style.color, alpha);
            DrawItem::Text {
                style,
                text,
                x,
                baseline: baseline + dy,
                tracking,
                shadow,
            }
        }
        DrawItem::Icon {
            path,
            x,
            y,
            size,
            stroke,
            color,
            shadow,
        } => DrawItem::Icon {
            path,
            x,
            y: y + dy,
            size,
            stroke,
            color: faded(color, alpha),
            shadow,
        },
        DrawItem::Picture {
            picture,
            mut rect,
            radius,
        } => {
            rect.y += dy;
            DrawItem::Picture {
                picture,
                rect,
                radius,
            }
        }
    }
}

/// A round dot of `side` pixels centered on `(x, y)`.
pub(super) fn dot(p: &mut Page, x: f32, y: f32, side: f32, color: u32) {
    let rect = p.rect(
        x - side / 2.0,
        y - side / 2.0,
        x + side / 2.0,
        y + side / 2.0,
    );
    p.shape(Shape::solid(rect, rect.w.min(rect.h) as f32 / 2.0, color));
}

pub(super) fn hovered(state: &UiState, rect: super::draw::Rect) -> bool {
    state.hover.is_some_and(|(x, y)| {
        HitRect {
            rect,
            action: Action::Inside,
        }
        .contains(x, y)
    })
}

/// A line of names that wraps, the active one white after a dot: the sections of a
/// one-column panel (`.secs`), the network's kinds (`.kind`) and the information's labels.
pub(super) struct Names {
    pub(super) style: TextStyle,
    pub(super) gap: f32,
    pub(super) row_gap: f32,
    /// The height of a line.
    pub(super) line: f32,
    /// The dot's side.
    pub(super) dot: f32,
    /// The dot's bottom over the baseline.
    pub(super) lift: f32,
    /// `None`: the active word moves aside for its dot. `Some(lead)`: the words keep their
    /// places, the dot `lead` before the first one and halfway in the gap before any other.
    pub(super) hang: Option<f32>,
}

impl Names {
    /// Each name's left edge and line, from `left`, a new line when the next passes `right`.
    pub(super) fn flow(
        &self,
        names: &[&str],
        active: Option<usize>,
        (left, right): (f32, f32),
        measure: &mut Measure,
    ) -> Vec<(f32, f32, usize)> {
        let mark = if self.hang.is_none() {
            2.0 * self.dot
        } else {
            0.0
        };
        let (mut x, mut line) = (left, 0);
        names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let width =
                    measure(&self.style, name, 0.0) + if Some(i) == active { mark } else { 0.0 };
                if x > left && x + width > right {
                    (x, line) = (left, line + 1);
                }
                let placed = (x, width, line);
                x += width + self.gap;
                placed
            })
            .collect()
    }

    pub(super) fn height(&self, lines: usize) -> f32 {
        lines as f32 * self.line + lines.saturating_sub(1) as f32 * self.row_gap
    }

    /// Draws the line from `top`; a click on a name gives `action` of its index. Returns the
    /// baseline of the last line and the bottom of the lines.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_in(
        &self,
        p: &mut Page,
        rows: Option<&Rows>,
        state: &UiState,
        names: &[&str],
        active: Option<usize>,
        (left, right, top): (f32, f32, f32),
        action: &dyn Fn(usize) -> Action,
        measure: &mut Measure,
    ) -> (f32, f32) {
        let placed = self.flow(names, active, (left, right), measure);
        let lines = placed.last().map_or(0, |&(_, _, l)| l + 1);
        let mut last = top;
        for (i, (name, &(x, width, line))) in names.iter().zip(&placed).enumerate() {
            let line_top = top + line as f32 * (self.line + self.row_gap);
            let baseline = baseline_in(line_top, self.line, self.style.size);
            last = baseline;
            let rect = p.rect(
                x - self.gap / 2.0,
                line_top - self.row_gap / 2.0,
                x + width + self.gap / 2.0,
                line_top + self.line + self.row_gap / 2.0,
            );
            let is_hovered = match rows {
                Some(r) => r.hovered(state, rect),
                None => hovered(state, rect),
            };
            let mut text_x = x;
            let alpha = if Some(i) == active {
                let center = match self.hang {
                    Some(lead) if i == 0 => x - lead,
                    Some(_) => x - self.gap / 2.0,
                    None => {
                        text_x += 2.0 * self.dot;
                        x + 0.27 * self.dot
                    }
                };
                let bottom = baseline - self.lift;
                dot(p, center, bottom - self.dot / 2.0, self.dot, white(1.0));
                1.0
            } else if is_hovered {
                DIM
            } else {
                FAINT
            };
            let style = TextStyle {
                color: white(alpha),
                ..self.style
            };
            p.text(style, name, text_x, baseline, 0.0);
            // The line is at least a click target tall; the gap splits between neighbours.
            p.hits.push(HitRect {
                rect,
                action: action(i),
            });
        }
        (last, top + self.height(lines))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw(
        &self,
        p: &mut Page,
        state: &UiState,
        names: &[&str],
        active: Option<usize>,
        place: (f32, f32, f32),
        action: &dyn Fn(usize) -> Action,
        measure: &mut Measure,
    ) -> (f32, f32) {
        self.draw_in(p, None, state, names, active, place, action, measure)
    }
}

/// Where a one-column panel goes: the window's edges and whether it is one.
fn one_column(p: &Page) -> bool {
    p.class == Class::Tall || p.compact
}

// ------------------------------------------------------------------------------ settings

/// What a settings section holds.
enum Block {
    /// The steps of a mode, one choice of `Key`.
    Ladder(Key),
    /// An `.op` row: the setting's name and its choices.
    Op(Key, Msg),
    /// The subtitle looks: the row that opens their page, or on a one-column panel the page.
    Looks,
    /// Installed version and update check/apply action row.
    Update,
}

/// Variant C's sections in their order: modes first.
const SECTIONS: [(Msg, &[Block]); 5] = [
    (
        Msg::Picture,
        &[
            Block::Ladder(Key::ImageQuality),
            Block::Op(Key::ImageEdgeUpscale, Msg::EdgeUpscaling),
            Block::Op(Key::HdrOutput, Msg::HdrOutput),
            Block::Op(Key::Hwdec, Msg::HardwareDecoding),
        ],
    ),
    (
        Msg::Motion,
        &[
            Block::Ladder(Key::Interp),
            Block::Op(Key::Pacing, Msg::Pacing),
            Block::Op(Key::CadenceDedup, Msg::DropRepeated),
            Block::Op(Key::Deinterlace, Msg::Deinterlace),
            Block::Op(Key::StillLock, Msg::SteadyStill),
        ],
    ),
    (
        Msg::Languages,
        &[
            Block::Op(Key::UiLang, Msg::UiLanguage),
            Block::Op(Key::AudioLang, Msg::PreferredAudio),
            Block::Op(Key::SubLang, Msg::PreferredSubtitles),
        ],
    ),
    (
        Msg::Subtitles,
        &[
            Block::Looks,
            Block::Op(Key::SubPosition, Msg::Position),
            Block::Op(Key::SubStyleAss, Msg::ApplyStyled),
        ],
    ),
    (
        Msg::Playback,
        &[
            Block::Op(Key::AutoplayNext, Msg::Autoplay),
            Block::Op(Key::KeepOpen, Msg::KeepOpen),
            Block::Op(Key::Resume, Msg::Resume),
            Block::Op(Key::ClickPause, Msg::ClickPause),
            Block::Op(Key::AutoUpdate, Msg::AutoUpdate),
            Block::Update,
        ],
    ),
];

/// The subtitle section.
const SUBTITLES: usize = 3;
/// The playback section, whose choices are longer.
const PLAYBACK: usize = 4;
/// "Completa", the last step of motion: struck through while the engine refuses it.
const FULL_MOTION: usize = 3;
/// "Redesenhada", the last step of the image: the network, whose kinds show under it.
const REDRAWN: usize = 4;

/// The sizes of the panel's text and the grid of its rows.
pub(super) struct Cfg {
    pub(super) head: TextStyle,
    pub(super) name: TextStyle,
    pub(super) choice: TextStyle,
    pub(super) rank: TextStyle,
    pub(super) word: TextStyle,
    /// The height of a row, and of each line of choices in it.
    pub(super) row: f32,
    /// Where the choices start, from the row's left edge.
    pub(super) opts: f32,
    /// The step between the two choices of a row; 0 lets them follow each other.
    pub(super) cell: f32,
    /// The room between choices that follow each other.
    pub(super) gap: f32,
    /// From a choice back to the middle of its dot.
    pub(super) lead: f32,
    /// From a ladder's left edge to the middle of its track.
    pub(super) rail: f32,
    pub(super) kinds: Names,
}

impl Cfg {
    fn new(p: &Page, one: bool) -> Self {
        let target = FLOOR_TARGET * p.density();
        let choice = p.style_min(
            if one { 29.0 } else { 27.0 },
            FLOOR_PRIMARY,
            400.0,
            white(FAINT),
        );
        let word = p
            .style_min(58.0, FLOOR_PRIMARY, 360.0, white(1.0))
            .opsz(72.0);
        let kind = p.style_min(32.0, FLOOR_PRIMARY, 400.0, white(FAINT));
        let (s, lk) = (choice.size / 27.0, word.size / 58.0);
        Cfg {
            head: p.style_min(36.0, FLOOR_PRIMARY, 400.0, white(DIM)).italic(),
            name: p.style_min(31.0, FLOOR_PRIMARY, 400.0, white(0.90)),
            choice,
            rank: p.style(17.0, 400.0, white(DIM)),
            word,
            row: p.v(if one { 74.0 } else { 61.0 }).max(target),
            opts: 0.0,
            cell: 0.0,
            gap: 44.0 * s,
            lead: 18.0 * s,
            rail: lk * if one { 18.0 } else { 11.0 },
            kinds: Names {
                gap: 34.0 * kind.size / 32.0,
                row_gap: 0.0,
                line: (49.0 * lk).max(target),
                dot: 11.0 * kind.size / 32.0,
                lift: 0.11 * kind.size,
                hang: None,
                style: kind,
            },
        }
    }

    /// The scale of the choices over the 27 px they are drawn at.
    pub(super) fn s(&self) -> f32 {
        self.choice.size / 27.0
    }

    /// From a heading's baseline down to its first row.
    pub(super) fn rise(&self) -> f32 {
        33.0 * self.head.size / 36.0
    }

    /// The baselines of the name and of the choices in the row at `top`.
    pub(super) fn baselines(&self, top: f32) -> (f32, f32) {
        let mid = top + self.row / 2.0;
        (mid + 0.306 * self.name.size, mid + 0.315 * self.choice.size)
    }
}

/// The hairline over a row.
pub(super) fn rule(p: &mut Page, left: f32, right: f32, top: f32) {
    p.fill(left, top, right, top + p.density(), white(0.18));
}

/// A column's left edge, width, where its choices start, and its sections.
type Column = (f32, f32, f32, Vec<usize>);

/// Sets where the choices of a column start: past its longest name, and early enough for its
/// longest pair of choices. Returns each section's step between two choices, and the width.
fn fit_column(
    cfg: &mut Cfg,
    (lang, one): (UiLang, bool),
    sections: &[usize],
    (width, room, opts): (f32, f32, f32),
    measure: &mut Measure,
) -> (Vec<f32>, f32) {
    let s = cfg.s();
    let (mut name, mut last) = (0.0f32, 0.0f32);
    let mut cells = Vec::new();
    for &section in sections {
        let base = match section {
            _ if one => 159.0,
            PLAYBACK => 150.0,
            _ => 130.0,
        };
        let (mut cell, mut second) = (base * s, 0.0f32);
        for block in SECTIONS[section].1 {
            let Block::Op(key, title) = block else {
                continue;
            };
            name = name.max(measure(&cfg.name, title.text(lang), 0.0));
            if let [a, b] = choice_names(*key, lang)[..] {
                cell = cell.max(measure(&cfg.choice, a, 0.0) + 40.0 * s);
                second = second.max(measure(&cfg.choice, b, 0.0));
            }
        }
        last = last.max(cell + second);
        cells.push(cell);
    }
    cfg.opts = opts.max(name + 27.0 * s).min((room - last).max(0.0));
    (cells, width.max(cfg.opts + last).min(room.max(width)))
}

/// The settings: three columns on a Wide window, two on a Medium one, and on a Tall or compact
/// window the open section alone under the line of section names. Rows of every column stand on
/// one grid and their choices start on one line. A ladder sets a mode in one click on its step; a
/// click on a choice picks it, on the row's name moves to the next; a click on a language puts it
/// first.
pub(super) fn settings(
    p: &mut Page,
    state: &UiState,
    view: &SettingsView,
    data: &UiData,
    measure: &mut Measure,
) {
    let one = one_column(p);
    let mut cfg = Cfg::new(p, one);
    let (w, u) = (p.width, p.v(1.0));
    let start = p.header + p.f(66.0, 16.0);
    let mut bottom = p.bar_top() - p.f(24.0, 16.0);
    if let Some((Notice::NotSaved | Notice::NotApplied | Notice::CannotOpen, _)) = state.notice {
        // The rows stop over that line while it shows; the rest scrolls in.
        let (style, baseline) = super::layout::setting_notice_line(p);
        bottom = bottom.min(baseline - style.size - p.f(24.0, 8.0));
    }
    let edge = p.v(EDGE);
    let (columns, first, top): (Vec<Column>, f32, f32) = if one {
        let width = w - 2.0 * edge;
        let open = usize::from(state.section).min(SECTIONS.len() - 1);
        let secs = p.style_min(32.0, FLOOR_PRIMARY, 400.0, white(FAINT));
        let (k, lead) = (secs.size / 32.0, 60.0 * cfg.word.size / 58.0);
        let names = Names {
            gap: 42.0 * k,
            row_gap: 8.0 * k,
            line: (1.2 * secs.size).max(FLOOR_TARGET * p.density()),
            dot: 12.0 * k,
            lift: 0.11 * secs.size,
            hang: Some(lead - cfg.rail),
            style: secs,
        };
        let titles = SECTIONS.map(|(name, _)| name.text(p.lang));
        // The names stand on the line of the steps' words, the dot on their track.
        let left = edge + lead;
        let lines = names
            .flow(&titles, Some(open), (left, edge + width), measure)
            .last()
            .map_or(1, |&(_, _, line)| line + 1);
        let below = start + names.height(lines);
        // A click between two names stays in the panel.
        let line = p.rect(edge, start, edge + width, below);
        p.hits.push(HitRect {
            rect: line,
            action: Action::Inside,
        });
        names.draw(
            p,
            state,
            &titles,
            Some(open),
            (left, edge + width, start),
            &|i| Action::Section(i as u8),
            measure,
        );
        let top = below + p.f(42.0, 14.0);
        if open == SUBTITLES && state.looks == LooksPage::Fonts {
            let first = top + cfg.head.size + cfg.rise();
            let place = (edge, width, first, bottom);
            return super::looks::font_list(p, state, view, &cfg, place, measure);
        }
        (vec![(edge, width, width / 2.0, vec![open])], top, top)
    } else {
        let first = (291.0 * u).max(start + cfg.head.size + cfg.rise());
        if state.looks != LooksPage::Closed {
            return super::looks::page(p, state, view, cfg, (first, bottom), measure);
        }
        let columns = if p.class == Class::Wide {
            let extra = (w - 2560.0 * u).max(0.0);
            vec![
                (edge, 600.0 * u, 340.0 * u, vec![0]),
                (796.0 * u + extra / 2.0, 640.0 * u, 384.0 * u, vec![1, 3]),
                (1536.0 * u + extra, 928.0 * u, 400.0 * u, vec![2, 4]),
            ]
        } else {
            let gap = p.f(100.0, 32.0);
            let column = (w - 2.0 * edge - gap) / 2.0;
            vec![
                (edge, column, 340.0 * u, vec![0, 2]),
                (edge + column + gap, column, 384.0 * u, vec![1, 3, 4]),
            ]
        };
        (columns, first, first - cfg.rise() - cfg.head.size)
    };
    let row = cfg.row;
    // The next line of the grid at or under `y`.
    let line = |y: f32| first + ((y - first) / row - 0.01).ceil().max(0.0) * row;
    let mut rows = Rows::new_scrolled(p, top, bottom, state.scroll);
    let (mut left, mut right) = (w, 0.0f32);
    for (c, (x, width, opts, sections)) in columns.iter().enumerate() {
        let room = columns
            .get(c + 1)
            .map_or(*width, |next| next.0 - x - 48.0 * u);
        let (cells, width) = fit_column(
            &mut cfg,
            (p.lang, one),
            sections,
            (*width, room, *opts),
            measure,
        );
        (left, right) = (left.min(*x), right.max(x + width));
        let mut y = first;
        for (n, &section) in sections.iter().enumerate() {
            let (title, blocks) = &SECTIONS[section];
            cfg.cell = cells[n];
            if !one {
                if n > 0 {
                    y = line(y) + 2.0 * row;
                }
                let baseline = y - cfg.rise();
                p.text(cfg.head, title.text(p.lang), *x, baseline, 0.0);
                rows.end(p, baseline - cfg.head.size, baseline, baseline);
            }
            for block in blocks.iter() {
                let place = (*x, width, y);
                y = match *block {
                    Block::Ladder(key) => {
                        // The first word's middle, not its line's top, answers the heading.
                        let from = if one {
                            y
                        } else {
                            y - 6.0 * cfg.word.size / 58.0
                        };
                        let place = (*x, width, from);
                        let below = ladder(p, &mut rows, state, view, &cfg, key, place, measure);
                        if one {
                            below + p.v(57.0)
                        } else if key == Key::ImageQuality {
                            line(below).max(first + 9.0 * row)
                        } else {
                            line(below)
                        }
                    }
                    Block::Looks if one => {
                        super::looks::column(p, &mut rows, state, view, &cfg, place, measure)
                    }
                    Block::Looks => {
                        super::looks::style_row(p, &mut rows, state, view, &cfg, place, measure)
                    }
                    Block::Op(key, name) => {
                        let named = (key, name.text(p.lang));
                        op(p, &mut rows, state, view, &cfg, named, place, measure)
                    }
                    Block::Update => update_row(p, &mut rows, state, data, &cfg, place, measure),
                };
            }
        }
    }
    rows.show(p, state.scroll, left, right);
}

/// `.lad`: the steps of `key` down a track, a dot on each, the larger one on the active step and
/// the track white down to it; "Completa" struck through on a dashed track while the engine
/// refuses it, and the network's kinds under "Redesenhada", whose lines stay reserved on every
/// step so that the rows below never move. Returns the bottom.
#[allow(clippy::too_many_arguments)]
fn ladder(
    p: &mut Page,
    rows: &mut Rows,
    state: &UiState,
    view: &SettingsView,
    cfg: &Cfg,
    key: Key,
    (x, width, top): (f32, f32, f32),
    measure: &mut Measure,
) -> f32 {
    #[derive(Clone, Copy, PartialEq)]
    enum Step {
        Passed,
        Active,
        Ahead,
        Refused,
    }
    let names = choice_names(key, p.lang);
    let refused = key == Key::Interp && view.full_refused;
    let mut active = view.values.active(key);
    if refused && active == FULL_MOTION {
        // The engine runs the camera mode instead.
        active = FULL_MOTION - 1;
    }
    let (lk, d) = (cfg.word.size / 58.0, p.density());
    let line = (84.0 * lk).max(FLOOR_TARGET * d);
    let track_x = x + cfg.rail;
    let track = (4.0 * lk).max(2.0 * d);
    let (small, large) = ((14.0 * lk).max(8.0 * d), (22.0 * lk).max(12.0 * d));
    let word_x = x + 60.0 * lk;
    let (mut y, mut above): (f32, Option<f32>) = (top, None);
    for (i, name) in names.iter().enumerate() {
        let step = if refused && i == FULL_MOTION {
            Step::Refused
        } else if i == active {
            Step::Active
        } else if i < active {
            Step::Passed
        } else {
            Step::Ahead
        };
        let center = y + line / 2.0;
        // The dots sit on the middle of the lowercase letters.
        let node = center + 6.0 * lk;
        if let Some(from) = above {
            let (l, r) = (track_x - track / 2.0, track_x + track / 2.0);
            if step == Step::Refused {
                let half = (3.0 * lk).max(1.5 * d) / 2.0;
                let mut at = from + lk * if i == active + 1 { 16.0 } else { 9.0 };
                while at < node {
                    let end = (at + 5.0 * lk).min(node);
                    p.fill(track_x - half, at, track_x + half, end, white(0.50));
                    at += 11.0 * lk;
                }
            } else {
                let alpha = if step == Step::Ahead { 0.30 } else { 1.0 };
                p.fill(l, from, r, node, white(alpha));
            }
        }
        match step {
            Step::Active => dot(p, track_x, node, large, white(1.0)),
            Step::Passed | Step::Ahead => dot(p, track_x, node, small, white(1.0)),
            Step::Refused => {}
        }
        above = Some(node);
        let area = p.rect(x, y, x + width, y + line);
        let alpha = match step {
            Step::Active => 1.0,
            _ if rows.hovered(state, area) => DIM,
            Step::Passed => 0.78,
            Step::Ahead => FAINT,
            Step::Refused => 0.34,
        };
        let style = TextStyle {
            color: white(alpha),
            ..cfg.word
        };
        let baseline = center + 19.0 * lk;
        p.text(style, name, word_x, baseline, 0.0);
        if step == Step::Refused {
            // The strikeout crosses the middle of the lowercase letters, or of the ideographs.
            let thick = (2.0 * lk).max(1.5 * d);
            let lift = if matches!(p.lang, UiLang::Ja | UiLang::Zh) {
                0.38
            } else {
                0.276
            };
            let mid = baseline - lift * style.size;
            let right = word_x + measure(&style, name, 0.0);
            p.fill(
                word_x,
                mid - thick / 2.0,
                right,
                mid + thick / 2.0,
                white(0.66),
            );
        }
        p.hits.push(HitRect {
            rect: area,
            action: Action::Setting(key, Some(i as u8)),
        });
        rows.end(p, y, baseline, y + line);
        y += line;
    }
    if key != Key::ImageQuality {
        return y;
    }
    let redrawn = active == REDRAWN;
    let below = y + cfg.kinds.line;
    if redrawn {
        // `.kind`: the network's kinds; "Desligada" is the steps above.
        let (baseline, _) = cfg.kinds.draw_in(
            p,
            Some(rows),
            state,
            &choice_names(Key::ImageNeural, p.lang)[1..],
            view.values.active(Key::ImageNeural).checked_sub(1),
            (word_x, x + width, y),
            &|i| Action::Setting(Key::ImageNeural, Some(i as u8 + 1)),
            measure,
        );
        rows.end(p, y, baseline, below);
    }
    y = below;
    let Some(folder) = view.folder_content else {
        return y;
    };
    let below = y + cfg.kinds.line;
    if redrawn {
        let area = p.rect(word_x, y, x + width, below);
        let s = cfg.s();
        let (label, mark, alpha) = match folder {
            FolderContentUi::CanRemember => (
                Msg::RememberFolder.text(p.lang).to_owned(),
                0.0,
                if rows.hovered(state, area) {
                    DIM
                } else {
                    FAINT
                },
            ),
            FolderContentUi::Remembered(content) => {
                let kind = match content {
                    crate::neural::Content::Anime => Msg::Anime,
                    crate::neural::Content::Film => Msg::Film,
                    crate::neural::Content::Unknown => Msg::Auto,
                };
                (
                    Msg::RememberedFolder.fill(p.lang, kind.text(p.lang)),
                    18.0 * s,
                    1.0,
                )
            }
        };
        let style = TextStyle {
            color: white(alpha),
            ..cfg.choice
        };
        let baseline = baseline_in(y, cfg.kinds.line, style.size);
        if mark > 0.0 {
            dot(p, word_x + 3.0 * s, baseline - 7.0 * s, 9.0 * s, white(1.0));
        }
        let room = (width - (word_x - x) - mark).max(0.0);
        let shown = fit(&label, &style, room, measure);
        p.text(style, &shown, word_x + mark, baseline, 0.0);
        p.hits.push(HitRect {
            rect: area,
            action: Action::RememberFolderContent,
        });
        rows.end(p, y, baseline, below);
    }
    below
}

/// Installed release version + check/update row under Reprodução.
fn update_row(
    p: &mut Page,
    rows: &mut Rows,
    state: &UiState,
    data: &UiData,
    cfg: &Cfg,
    (x, width, top): (f32, f32, f32),
    measure: &mut Measure,
) -> f32 {
    let lang = p.lang;
    let name = match data.version.as_deref() {
        Some(v) => format!("{} {v}", Msg::VersionLabel.text(lang)),
        None => Msg::VersionLabel.text(lang).to_owned(),
    };
    let (label, dot, alpha, act) = if crate::update::managed_package().is_some() {
        (
            Msg::UpdateManaged.text(lang).to_owned(),
            None,
            Some(FAINT),
            None,
        )
    } else {
        match &data.update {
            UpdateUi::Available(v) => (
                Msg::UpdateAvailable.fill(lang, v),
                Some(0),
                Some(1.0),
                Some(Action::UpdateApply),
            ),
            UpdateUi::Downloading(v, Some(pct)) => (
                Msg::UpdateDownloading.fill(lang, format!("{v} · {pct}%")),
                None,
                Some(DIM),
                None,
            ),
            UpdateUi::Downloading(v, None) => (
                Msg::UpdateDownloadingPlain.fill(lang, v),
                None,
                Some(DIM),
                None,
            ),
            UpdateUi::Installing(_) => (
                Msg::UpdateInstalling.text(lang).to_owned(),
                None,
                Some(DIM),
                None,
            ),
            UpdateUi::Failed(kind) => (
                format!(
                    "{} · {}",
                    super::text::update_error_msg(*kind).text(lang),
                    Msg::UpdateRetry.text(lang)
                ),
                None,
                Some(1.0),
                Some(Action::UpdateApply),
            ),
            UpdateUi::Checking => (
                Msg::UpdateChecking.text(lang).to_owned(),
                None,
                Some(DIM),
                None,
            ),
            UpdateUi::UpToDate => (
                Msg::UpdateUpToDate.text(lang).to_owned(),
                None,
                None,
                Some(Action::UpdateCheck),
            ),
            UpdateUi::None => (
                Msg::UpdateCheck.text(lang).to_owned(),
                None,
                None,
                Some(Action::UpdateCheck),
            ),
        }
    };
    let room = (width - cfg.lead).max(0.0);
    let shown = fit(&label, &cfg.choice, room, measure);
    let offer = Offer {
        choices: vec![(shown, 0.0, alpha)],
        ranks: Vec::new(),
        dot,
        gap: None,
    };
    op_offer(
        p,
        rows,
        state,
        cfg,
        (&name, act),
        &offer,
        &|_| act.unwrap_or(Action::Inside),
        (x, width, top),
        measure,
    )
}

/// One `.op` row of setting `key` whose top (its rule) is at `top`: see [`op_offer`].
#[allow(clippy::too_many_arguments)]
pub(super) fn op(
    p: &mut Page,
    rows: &mut Rows,
    state: &UiState,
    view: &SettingsView,
    cfg: &Cfg,
    (key, name): (Key, &str),
    (x, width, top): (f32, f32, f32),
    measure: &mut Measure,
) -> f32 {
    let start = p.items.len();
    let hits_start = p.hits.len();
    let locked_update = key == Key::AutoUpdate && crate::update::managed_package().is_some();
    // The choices: their words, each with the room before it (its rank) and its color.
    let languages: Option<&[LanguageChoice]> = match key {
        Key::AudioLang => Some(&view.audio),
        Key::SubLang => Some(&view.subtitle),
        _ => None,
    };
    let offer = match languages {
        Some(languages) => {
            let mut rank = 0;
            let mut ranks = Vec::new();
            let choices = languages
                .iter()
                .map(|l| {
                    let mark = if l.ranked {
                        rank += 1;
                        let text = rank.to_string();
                        let mark = measure(&cfg.rank, &text, 0.0) + 5.0 * cfg.s();
                        ranks.push(Some(text));
                        mark
                    } else {
                        ranks.push(None);
                        0.0
                    };
                    (l.name.clone(), mark, l.ranked.then_some(1.0))
                })
                .collect();
            Offer {
                choices,
                ranks,
                dot: None,
                gap: Some(32.0 * cfg.s()),
            }
        }
        None => {
            // The language row shows the language the interface speaks, whatever set it.
            let active = if key == Key::UiLang {
                p.lang as usize
            } else if locked_update {
                1
            } else {
                view.values.active(key)
            };
            Offer::dotted(cfg, &choice_names(key, p.lang), Some(active))
        }
    };
    let name_action = languages.is_none().then_some(Action::Setting(key, None));
    let bottom = op_offer(
        p,
        rows,
        state,
        cfg,
        (name, name_action),
        &offer,
        &|i| Action::Setting(key, Some(i as u8)),
        (x, width, top),
        measure,
    );
    if matches!(key, Key::ImageEdgeUpscale | Key::HdrOutput) && !view.values.image_quality {
        // The contour upscale and HDR output belong to the image graph, which "Original" turns off.
        for item in &mut p.items[start..] {
            *item = moved(item.clone(), 0, 0.45);
        }
    }
    if locked_update {
        p.hits.truncate(hits_start);
        for item in &mut p.items[start..] {
            *item = moved(item.clone(), 0, 0.45);
        }
    }
    bottom
}

/// The choices of an `.op` row.
pub(super) struct Offer {
    /// Each choice's word, the room before it (its rank) and its alpha; `None` is faint, and
    /// brighter under the cursor.
    choices: Vec<(String, f32, Option<f32>)>,
    /// The rank before each choice, or none.
    ranks: Vec<Option<String>>,
    /// The choice with a dot before it.
    dot: Option<usize>,
    /// The room between choices that follow each other; `None` sets them on the row's cells.
    gap: Option<f32>,
}

impl Offer {
    /// `words` with a dot before the active one: two on the row's cells, more in a line.
    pub(super) fn dotted(cfg: &Cfg, words: &[&str], active: Option<usize>) -> Self {
        Offer {
            choices: words
                .iter()
                .enumerate()
                .map(|(i, word)| (word.to_string(), 0.0, (Some(i) == active).then_some(1.0)))
                .collect(),
            ranks: Vec::new(),
            dot: active,
            gap: (words.len() > 2 || cfg.cell == 0.0).then_some(cfg.gap),
        }
    }
}

/// An `.op` row whose top (its rule) is at `top`: the name, and the choices from the column's
/// line on. Choices past the right edge go on another line there; a name or a choice too long
/// for the column gets the whole line, the choices under it. A click on a choice gives `action`
/// of its index, one on the name `name_action`. Returns the bottom.
#[allow(clippy::too_many_arguments)]
pub(super) fn op_offer(
    p: &mut Page,
    rows: &mut Rows,
    state: &UiState,
    cfg: &Cfg,
    (name, name_action): (&str, Option<Action>),
    offer: &Offer,
    action: &dyn Fn(usize) -> Action,
    (x, width, top): (f32, f32, f32),
    measure: &mut Measure,
) -> f32 {
    let (right, s) = (x + width, cfg.s());
    rule(p, x, right, top);
    let widths: Vec<f32> = offer
        .choices
        .iter()
        .map(|(choice, mark, _)| mark + measure(&cfg.choice, choice, 0.0))
        .collect();
    let flow = |left: f32| {
        let (mut cx, mut line) = (left, 0usize);
        widths
            .iter()
            .enumerate()
            .map(|(i, w)| {
                if i > 0 && cx + w > right + 0.5 {
                    (cx, line) = (left, line + 1);
                }
                let placed = (cx, line);
                cx += match offer.gap {
                    Some(gap) => w + gap,
                    None => cfg.cell.max(w + 40.0 * s),
                };
                placed
            })
            .collect::<Vec<_>>()
    };
    let named = measure(&cfg.name, name, 0.0);
    let beside = (x + cfg.opts).max(x + named + 27.0 * s);
    let mut placed = flow(beside);
    // The lines the name keeps for itself.
    let mut first = 0;
    let past = placed
        .iter()
        .zip(&widths)
        .any(|(&(cx, _), w)| cx + w > right + 0.5);
    let pushed = beside > x + cfg.opts + 0.5 && placed.last().is_some_and(|&(_, line)| line > 0);
    if past || pushed {
        first = 1;
        placed = flow(x + cfg.lead);
    }
    let lines = placed.last().map_or(1, |&(_, line)| line + 1);
    let bottom = top + (first + lines) as f32 * cfg.row;
    let (name_base, _) = cfg.baselines(top);
    let shown = fit(name, &cfg.name, width, measure);
    p.text(cfg.name, &shown, x, name_base, 0.0);
    let pad = offer.gap.unwrap_or(44.0 * s) / 2.0;
    let mut last = name_base;
    for (i, ((choice, mark, alpha), (&(cx, line), w))) in offer
        .choices
        .iter()
        .zip(placed.iter().zip(&widths))
        .enumerate()
    {
        let band = top + (first + line) as f32 * cfg.row;
        let (_, base) = cfg.baselines(band);
        let rect = p.rect(cx - pad, band, cx + w + pad, band + cfg.row);
        let alpha = alpha.unwrap_or(if rows.hovered(state, rect) {
            DIM
        } else {
            FAINT
        });
        if offer.dot == Some(i) {
            dot(p, cx - cfg.lead, base - 7.0 * s, 9.0 * s, white(alpha));
        }
        if let Some(Some(rank)) = offer.ranks.get(i) {
            p.text(cfg.rank, rank, cx, base - 8.0 * s, 0.0);
        }
        let style = TextStyle {
            color: white(alpha),
            ..cfg.choice
        };
        p.text(style, choice, cx + mark, base, 0.0);
        p.hits.push(HitRect {
            rect,
            action: action(i),
        });
        last = base;
    }
    if let Some(name_action) = name_action {
        let end = x + named.max(FLOOR_TARGET * p.density());
        p.hits.push(HitRect {
            rect: p.rect(x, top, end, top + cfg.row),
            action: name_action,
        });
    }
    rows.end(p, top, last.max(name_base), bottom);
    bottom
}

// ------------------------------------------------------------------------------ tracks

/// The track sheet on a Tall or compact window: "Áudio" and "Legenda" as tabs, the open one
/// white with a dot, its entries under them, the whole centred between the header and the bar.
pub(super) fn tracks_one(
    p: &mut Page,
    state: &UiState,
    columns: &[(&str, &[TrackItem], bool)],
    night_mode: bool,
    measure: &mut Measure,
) {
    let edge = p.v(EDGE);
    let density = p.density();
    let dot_x = p.f(50.0, 14.0);
    let left = edge + dot_x;
    let right = p.width - edge;
    let head = p.style(38.0, 400.0, white(FAINT)).italic();
    let tab_gap = p.v(64.0).max(head.size * 1.6);
    let tab_dot = (head.size * 18.0 / 84.0 * 1.4).max(6.0 * density);
    let tab_dot_x = (head.size * 0.62).max(tab_dot + 6.0 * density);
    let below_tabs = p.f(46.0, 10.0);
    let gap = p.f(44.0, 10.0);
    let detail_gap = p.f(6.0, 1.0);
    let mark = p.f(18.0, 6.0);
    let name_style = p
        .style_min(84.0, FLOOR_PRIMARY, 350.0, white(FAINT))
        .opsz(72.0);
    let detail_style = p.style(34.0, 400.0, white(FAINT));
    let open = usize::from(state.section).min(columns.len() - 1);
    let (_, items, audio) = columns[open];
    let entry = |item: &TrackItem| {
        1.02 * name_style.size
            + if item.detail.is_some() {
                detail_gap + 1.3 * detail_style.size
            } else {
                0.0
            }
    };
    let night_h = if audio { p.f(68.0, 36.0) } else { 0.0 };
    let list: f32 = items.iter().map(entry).sum::<f32>()
        + gap * items.len().saturating_sub(1) as f32
        + if audio { gap + night_h } else { 0.0 };
    let height = head.size + below_tabs + list;
    let (header, bar) = (p.header, p.bar_top());
    let top = (header + (bar - header - height) / 2.0).max(header + p.f(40.0, 16.0));
    // The tabs, on a line box of one em.
    let tabs = p.rect(left - dot_x, top, right, top + head.size + below_tabs);
    p.hits.push(HitRect {
        rect: tabs,
        action: Action::Inside,
    });
    let baseline = baseline_in(top, head.size, head.size);
    let mut x = left;
    for (i, (name, _, _)) in columns.iter().enumerate() {
        let width = measure(&head, name, 0.0);
        let pad = ((FLOOR_TARGET * density - head.size) / 2.0).max(0.0);
        let rect = p.rect(
            x - tab_gap / 2.0,
            top - pad,
            x + width + tab_gap / 2.0,
            top + head.size + pad,
        );
        let alpha = if i == open {
            dot(
                p,
                x - tab_dot_x + tab_dot / 2.0,
                top + head.size * 0.56,
                tab_dot,
                white(1.0),
            );
            1.0
        } else if hovered(state, rect) {
            SOFT
        } else {
            FAINT
        };
        p.text(
            TextStyle {
                color: white(alpha),
                ..head
            },
            name,
            x,
            baseline,
            0.0,
        );
        p.hits.push(HitRect {
            rect,
            action: Action::Section(i as u8),
        });
        x += width + tab_gap;
    }
    let list_top = top + head.size + below_tabs;
    let list_bottom = bar - p.f(24.0, 16.0);
    let list_room = list_bottom - list_top;
    let fade = p.f(48.0, 28.0);
    let max_scroll = if list > list_room + 0.5 {
        (list - list_room + fade).ceil()
    } else {
        0.0
    };
    let selectable_subs = if audio {
        0
    } else {
        items
            .iter()
            .filter(|t| t.id.is_some() || t.external)
            .count()
    };
    let show_secondary = !audio && selectable_subs >= 2;
    let pill_size = p.f(34.0, 22.0);
    let pill_gap = p.f(16.0, 10.0);
    let pill_hit_w = super::layout::secondary_pill_metrics(density, pill_size).3;
    let pill_reserve = if show_secondary {
        pill_hit_w + pill_gap
    } else {
        0.0
    };
    let scroll_dy = state.scroll.clamp(0.0, max_scroll);
    let mut rows = Rows::new_scrolled(p, list_top, list_bottom, scroll_dy);
    let mut y = list_top;
    for item in items {
        let height = entry(item);
        let action = super::layout::pick(item, audio);
        let has_pill = show_secondary && !item.active && (item.id.is_some() || item.external);
        let rect_right = if has_pill { right - pill_hit_w } else { right };
        let rect = p.rect(
            left - dot_x,
            y - gap / 2.0,
            rect_right,
            y + height + gap / 2.0,
        );
        let (name_alpha, detail_alpha) = if item.active || item.secondary {
            (1.0, DIM)
        } else if rows.hovered(state, rect) {
            (DIM, SOFT)
        } else {
            (FAINT, FAINT)
        };
        if item.active || item.secondary {
            let at = y + name_style.size * 0.452 + 0.01 * name_style.size + mark / 2.0;
            let dot_color = if item.active {
                white(1.0)
            } else {
                rgba(245, 194, 96, 1.0)
            };
            dot(p, left - dot_x + mark / 2.0, at, mark, dot_color);
        }
        let row_room = if show_secondary && !item.active && (item.id.is_some() || item.external) {
            (right - left - pill_reserve).max(0.0)
        } else {
            right - left
        };
        let style = TextStyle {
            color: white(name_alpha),
            ..name_style
        };
        let name = fit(&item.name, &style, row_room, measure);
        let mut baseline = baseline_in(y, 1.02 * style.size, style.size);
        p.text(style, &name, left, baseline, 0.0);
        if let Some(detail) = &item.detail {
            let style = TextStyle {
                color: white(detail_alpha),
                ..detail_style
            };
            let detail = fit(detail, &style, row_room, measure);
            let line_top = y + 1.02 * name_style.size + detail_gap;
            baseline = baseline_in(line_top, 1.3 * style.size, style.size);
            p.text(style, &detail, left, baseline, 0.0);
        }
        if let Some(action) = action {
            p.hits.push(HitRect { rect, action });
        }
        if show_secondary
            && !item.active
            && (item.id.is_some() || item.external)
            && let Some((pill_hit, _)) = super::layout::draw_secondary_pill(
                p,
                item,
                (
                    right,
                    y + name_style.size * 0.452 + 0.01 * name_style.size + mark / 2.0,
                    pill_size,
                    scroll_dy,
                ),
                state.hover,
                Some((list_top, list_bottom)),
                measure,
            )
        {
            p.hits.push(pill_hit);
        }
        rows.end(p, y, baseline, y + height);
        y += height + gap;
    }
    if audio {
        let rect = p.rect(left - dot_x, y - gap / 2.0, right, y + night_h + gap / 2.0);
        let hov = rows.hovered(state, rect);
        let alpha = if night_mode {
            1.0
        } else if hov {
            DIM
        } else {
            FAINT
        };
        let size = (mark * 0.85).max(8.0 * density);
        let mid = y + night_h * 0.5;
        let cx = left - dot_x + size / 2.0;
        if night_mode {
            dot(p, cx, mid, size, rgba(245, 194, 96, 1.0));
        } else {
            dot(p, cx, mid, size, white(if hov { SOFT } else { FAINT }));
            dot(p, cx, mid, (size - 3.0).max(2.0), rgba(14, 14, 16, 0.92));
        }
        let night_style = p.style_min(38.0, FLOOR_TEXT, 400.0, white(alpha)).italic();
        let label = fit(
            Msg::NightMode.text(p.lang),
            &night_style,
            right - left,
            measure,
        );
        let baseline = baseline_in(y, night_h, night_style.size);
        p.text(night_style, &label, left, baseline, 0.0);
        p.hits.push(HitRect {
            rect,
            action: Action::ToggleNightMode,
        });
        rows.end(p, y, baseline, y + night_h);
    }
    rows.show(p, state.scroll, left - dot_x, right);
}

// ------------------------------------------------------------------------------ help modal

/// Keyboard shortcuts help modal (`?` / `F1`), driven by [`super::shortcuts::SHORTCUTS`].
/// Uses tonal surfaces and uniform 1 px borders (no thick colored sidebars).
pub(super) fn help(p: &mut Page, state: &UiState, measure: &mut Measure) {
    use super::shortcuts::{Group, SHORTCUTS};
    let (w, _h, u, d) = (p.width, p.height, p.v(1.0), p.density());
    let edge = p.v(EDGE);
    let top_min = p.header + p.f(32.0, 14.0);
    let bottom_max = p.bar_top() - p.f(28.0, 14.0);
    let one = one_column(p);
    let panel_w = if one {
        (w - 2.0 * edge).max(200.0 * d)
    } else {
        (w - 2.0 * edge).min(1760.0 * u).max(600.0 * d)
    };
    let panel_x = ((w - panel_w) / 2.0).round();
    let pad_x = p.f(44.0, 20.0);
    let pad_y = p.f(34.0, 14.0);
    let title_style = p
        .style_min(52.0, FLOOR_PRIMARY, 360.0, white(1.0))
        .opsz(72.0);
    let head_style = p.style_min(30.0, FLOOR_PRIMARY, 420.0, white(DIM)).italic();
    let key_style = p.style_min(22.0, 14.0, 500.0, white(0.95));
    let label_style = p.style_min(24.0, 14.0, 400.0, white(SOFT));
    let col_gap = p.f(72.0, 28.0);
    let inner_w = (panel_w - 2.0 * pad_x).max(160.0 * d);
    let col_w = if one {
        inner_w
    } else {
        ((inner_w - col_gap) / 2.0).max(160.0 * d)
    };
    let row_h = p.f(44.0, 23.0);
    let head_h = p.f(42.0, 22.0);
    let group_gap = p.f(24.0, 10.0);
    let col_groups: Vec<Vec<Group>> = if one {
        vec![Group::ALL.to_vec()]
    } else {
        vec![
            vec![Group::Playback, Group::Navigation, Group::ImageCapture],
            vec![Group::AudioSubtitles, Group::WindowPanels],
        ]
    };
    let col_height = |groups: &[Group]| -> f32 {
        let mut ch = 0.0;
        for (gi, &g) in groups.iter().enumerate() {
            if gi > 0 {
                ch += group_gap;
            }
            let count = SHORTCUTS.iter().filter(|s| s.group == g).count();
            ch += head_h + count as f32 * row_h;
        }
        ch
    };
    let content_h = col_groups
        .iter()
        .map(|gs| col_height(gs))
        .fold(0.0f32, f32::max);
    let title_h = title_style.size * 1.15;
    let title_gap = p.f(24.0, 10.0);
    let desired_h = pad_y * 2.0 + title_h + title_gap + content_h;
    let max_h = (bottom_max - top_min).max(140.0 * d);
    let panel_h = desired_h.min(max_h);
    let panel_y = (top_min + (max_h - panel_h) / 2.0).round();
    let radius = p.f(18.0, 10.0);

    let outer = p.rect(panel_x, panel_y, panel_x + panel_w, panel_y + panel_h);
    let inner = p.rect(
        panel_x + 1.0,
        panel_y + 1.0,
        panel_x + panel_w - 1.0,
        panel_y + panel_h - 1.0,
    );
    p.shape(Shape::solid(outer, radius, white(0.14)));
    p.shape(Shape::solid(
        inner,
        (radius - 1.0).max(0.0),
        rgba(14, 15, 20, 0.92),
    ));
    p.hits.push(HitRect {
        rect: outer,
        action: Action::Inside,
    });

    let title_x = panel_x + pad_x;
    let title_base = baseline_in(panel_y + pad_y, title_h, title_style.size);
    p.text(
        title_style,
        Msg::HelpTitle.text(p.lang),
        title_x,
        title_base,
        0.0,
    );

    let list_top = panel_y + pad_y + title_h + title_gap;
    let list_bottom = panel_y + panel_h - pad_y;
    let mut rows = Rows::new_scrolled(p, list_top, list_bottom, state.scroll);
    let key_pad_x = p.f(12.0, 6.0);
    let key_h = p.f(30.0, 20.0);
    let key_r = p.f(7.0, 4.0);
    for (ci, groups) in col_groups.iter().enumerate() {
        let cx = panel_x + pad_x + ci as f32 * (col_w + col_gap);
        let mut y = list_top;
        for (gi, &group) in groups.iter().enumerate() {
            if gi > 0 {
                y += group_gap;
            }
            let hbase = baseline_in(y, head_h, head_style.size);
            p.text(head_style, group.label(p.lang), cx, hbase, 0.0);
            p.fill(
                cx,
                y + head_h - p.f(6.0, 3.0),
                cx + col_w,
                y + head_h - p.f(6.0, 3.0) + d,
                white(0.14),
            );
            rows.end(p, y, hbase, y + head_h);
            y += head_h;
            for sc in SHORTCUTS.iter().filter(|s| s.group == group) {
                let rbase = baseline_in(y, row_h, label_style.size);
                let keys = sc.keys_text(p.lang);
                let kw = measure(&key_style, keys, 0.0);
                let cap_w = (kw + 2.0 * key_pad_x).min(col_w * 0.48);
                let cap_top = y + (row_h - key_h) / 2.0;
                let cap_outer = p.rect(cx, cap_top, cx + cap_w, cap_top + key_h);
                let cap_inner = p.rect(
                    cx + 1.0,
                    cap_top + 1.0,
                    (cx + cap_w - 1.0).max(cx + 1.0),
                    (cap_top + key_h - 1.0).max(cap_top + 1.0),
                );
                p.shape(Shape::solid(cap_outer, key_r, white(0.18)));
                p.shape(Shape::solid(
                    cap_inner,
                    (key_r - 1.0).max(0.0),
                    rgba(24, 26, 34, 0.88),
                ));
                let kbase = baseline_in(cap_top, key_h, key_style.size);
                let ktext = fit(
                    keys,
                    &key_style,
                    (cap_w - 2.0 * key_pad_x).max(0.0),
                    measure,
                );
                p.text(key_style, &ktext, cx + key_pad_x, kbase, 0.0);

                let lx = cx + cap_w + p.f(18.0, 10.0);
                let lroom = (cx + col_w - lx).max(0.0);
                let ltext = fit(sc.label.text(p.lang), &label_style, lroom, measure);
                p.text(label_style, &ltext, lx, rbase, 0.0);
                rows.end(p, y, rbase.max(kbase), y + row_h);
                y += row_h;
            }
        }
    }
    rows.show(p, state.scroll, panel_x + pad_x, panel_x + panel_w - pad_x);
}
