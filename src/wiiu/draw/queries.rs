//! Numbers of samples that pass the depth test.
//!
//! References: for the ZPASS_DONE event and SET_PREDICATION the AMD Radeon R6xx/R7xx and
//! Evergreen 3D programming guides, https://www.x.org/docs/AMD/old/
//!
//! The host counts parts of a query, since a query of the title may go over several
//! passes. The results reach the memory of the guest when the title asks for them after
//! it has waited for the GPU or after two fields, and at the latest with the end of the
//! second picture that follows. Only then does the title wait for the host.
//!
//! Assumptions:
//! - The public headers do not declare the functions for queries. A title passes a type
//!   and the address of a query to GX2QueryBegin and GX2QueryEnd, and that address and
//!   the one of a result of 64 bits to GX2QueryGetOcclusionResult, which returns whether
//!   the result is there. Queries of a title are 64 bytes apart.
//! - A query holds for each of four depth units the counter at the start and at the end, with the highest bit set once it is written. Only the first unit counts here.
//! - Some hosts only tell whether anything is visible. Everything the scissor lets
//!   through counts then.
use super::*;
use crate::wiiu::video::write_query;
use std::sync::mpsc::Receiver;

/// Parts in a batch, the most a host allows.
pub(super) const PARTS: u32 = 4096;
/// Two fields in core cycles.
const DUE: u64 = 2 * memory::SECOND * memory::TICK * 1001 / 60_000;

/// A part that the host counts.
#[derive(Clone, Copy)]
struct Part {
    batch: u64,
    index: u32,
    /// Samples of the host for each one of the console.
    samples: f32,
    /// Samples of the console in the area that can be drawn to.
    area: u64,
}

struct Query {
    at: u32,
    picture: u64,
    /// Time of the end.
    cycles: u64,
    /// The title has waited for the GPU since then.
    due: bool,
    parts: Vec<Part>,
}

/// Results of a batch, still at the host or as numbers.
enum Counts {
    Waiting(Receiver<(w::Buffer, w::SubmissionIndex)>),
    Known(Vec<u64>),
}

#[derive(Default)]
pub(super) struct Queries {
    /// Between start and end.
    open: Vec<Query>,
    ended: VecDeque<Query>,
    /// The part that the last draw belongs to.
    pub part: Option<u32>,
    counts: BTreeMap<u64, Counts>,
}
impl Queries {
    pub fn active(&self) -> bool {
        !self.open.is_empty()
    }
}

impl Front {
    pub(super) fn begin_query(&mut self, at: u32) {
        let q = &mut self.queries;
        q.part = None;
        q.open.retain(|o| o.at != at);
        q.ended.retain(|o| o.at != at);
        q.open.push(Query {
            at,
            picture: 0,
            cycles: 0,
            due: false,
            parts: Vec::new(),
        });
    }
    pub(super) fn end_query(&mut self, at: u32, m: &mut Memory) {
        let q = &mut self.queries;
        q.part = None;
        let Some(i) = q.open.iter().position(|o| o.at == at) else {
            // A state was restored in between.
            write_query(m, at, 1 << 20);
            return;
        };
        let mut query = q.open.remove(i);
        query.picture = self.images.picture;
        query.cycles = m.cycles;
        q.ended.push_back(query);
    }
    /// The part for a draw. `area` is the scissor and `samples` those of the console.
    pub(super) fn query_part(&mut self, area: [u32; 4], samples: u32, open: [u32; 2]) -> u32 {
        let q = &mut self.queries;
        if q.open.is_empty() {
            return NONE;
        }
        let [scale, host] = open;
        let area =
            u64::from(area[2]) * u64::from(area[3]) / u64::from(scale * scale) * u64::from(samples);
        if let Some(part) = q.part {
            for query in &mut q.open {
                if let Some(last) = query.parts.last_mut() {
                    last.area = last.area.max(area);
                }
            }
            return part;
        }
        if self.batch.queries == 0 {
            let (send, receive) = std::sync::mpsc::channel();
            self.batch.counts = Some(send);
            let waiting = Counts::Waiting(receive);
            q.counts.insert(self.batch.number, waiting);
        }
        let index = self.batch.queries;
        self.batch.queries += 1;
        q.part = Some(index);
        for query in &mut q.open {
            query.parts.push(Part {
                batch: self.batch.number,
                index,
                samples: (scale * scale * host) as f32 / samples as f32,
                area,
            });
        }
        index
    }
    fn count(&mut self, part: Part) -> Result<u64, String> {
        let error = "no counts from the GPU";
        let counts = self.queries.counts.get_mut(&part.batch).ok_or(error)?;
        if let Counts::Waiting(receive) = counts {
            let (buffer, id) = receive.recv().map_err(|_| error)?;
            buffer.slice(..).map_async(w::MapMode::Read, |_| {});
            let _ = self.device.poll(w::PollType::Wait {
                submission_index: Some(id),
                timeout: None,
            });
            let data = buffer.slice(..).get_mapped_range();
            let data = data.map_err(|e| e.to_string())?;
            let numbers = data.chunks_exact(8);
            *counts = Counts::Known(
                numbers
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap_or_default()))
                    .collect(),
            );
        }
        let Counts::Known(list) = counts else {
            return Err(error.into());
        };
        let count = list.get(part.index as usize).copied().unwrap_or(0);
        Ok(match count {
            0 => 0,
            _ if !self.caps.counts => part.area.max(1),
            n => ((n as f64 / f64::from(part.samples)).round() as u64).max(1),
        })
    }
    /// Writes the results of the oldest queries as long as `ready` holds.
    fn settle_ended(
        &mut self,
        m: &mut Memory,
        ready: impl Fn(&Query) -> bool,
    ) -> Result<(), String> {
        while self.queries.ended.front().is_some_and(&ready) {
            let Some(query) = self.queries.ended.pop_front() else {
                break;
            };
            let current = self.batch.number;
            if query.parts.iter().any(|p| p.batch == current) {
                self.submit(false);
            }
            let mut sum = 0u64;
            for part in &query.parts {
                sum = sum.saturating_add(self.count(*part)?);
            }
            write_query(m, query.at, sum.min(u64::MAX >> 1));
        }
        let q = &self.queries;
        let left = q.ended.iter().chain(&q.open).flat_map(|q| &q.parts);
        let first = left.map(|p| p.batch).min().unwrap_or(self.batch.number);
        self.queries.counts.retain(|&batch, _| batch >= first);
        Ok(())
    }
    /// With the end of a picture.
    pub(super) fn settle_queries(&mut self, m: &mut Memory, until: u64) -> Result<(), String> {
        self.settle_ended(m, |q| q.picture <= until)
    }
    pub(super) fn queries_due(&mut self) {
        self.queries.ended.iter_mut().for_each(|q| q.due = true);
    }
    /// The title asks for the result of a query.
    pub(super) fn ask_query(&mut self, at: u32, m: &mut Memory) -> Result<(), String> {
        let now = m.cycles;
        let mut ended = self.queries.ended.iter();
        let Some(q) = ended.find(|q| q.at == at) else {
            return Ok(());
        };
        if !q.due && now.saturating_sub(q.cycles) < DUE {
            return Ok(());
        }
        let last = q.cycles;
        self.settle_ended(m, |q| q.cycles <= last)
    }
}
