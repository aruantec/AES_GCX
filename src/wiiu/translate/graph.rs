//! Control flow of a program as a graph.
//!
//! The hardware runs a group of pixels through one instruction stream and keeps a stack of
//! masks. What a pixel computes does not depend on the others in the group, so that here a
//! single pixel follows the program with a stack of its own. Each address together with
//! the stack is a node. The masks are then part of the graph and need no code.
//!
//! The manual describes ELSE as popping before it inverts the state and also when its jump
//! is taken. The order is chosen that gives the stack the same depth on all ways to an
//! address.

use super::super::latte::{AluMode, Condition, Control, ControlOp, FlowOp, Shader};
use std::collections::HashMap;

const NODES: usize = 4096;
const DEPTH: usize = 64;
/// The hardware skips calls behind this depth.
const CALLS: usize = 32;

/// Node for the end of the program.
pub(super) const END: usize = 0;

/// Condition of a control flow instruction besides the active mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Test {
    /// Number and required value of a boolean constant.
    pub(super) boolean: Option<(u32, bool)>,
    /// Fails for killed pixels.
    pub(super) valid: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Next {
    End,
    Go(usize),
    /// Depends on the pixels that the predicates of the clause leave active.
    Mask(usize, usize),
    Test(Test, usize, usize),
    /// Start of a loop: first node of the body, and where to go without a round.
    Loop(Option<Test>, usize, usize),
    /// End of a loop: another round, or leave.
    Again(usize, usize),
}

impl Next {
    pub(super) fn targets(self) -> [Option<usize>; 2] {
        match self {
            Self::End => [None; 2],
            Self::Go(a) => [Some(a), None],
            Self::Mask(a, b) | Self::Test(_, a, b) | Self::Loop(_, a, b) | Self::Again(a, b) => {
                [Some(a), Some(b)]
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Node {
    pub(super) address: u32,
    /// The node leaves the loop that started at this node and has no instruction.
    pub(super) leaves: Option<usize>,
    /// The loop that ends here.
    pub(super) ends: Option<usize>,
    pub(super) next: Next,
    /// First node that all ways from here reach.
    pub(super) join: Option<usize>,
}

#[derive(Debug)]
pub(super) struct Graph {
    pub(super) nodes: Vec<Node>,
    pub(super) entry: usize,
    /// LOOP_END and exit of a loop by its first node.
    pub(super) loops: HashMap<usize, (Option<usize>, Option<usize>)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Entry {
    /// The pixel was active.
    Push(bool),
    /// Address and node of the start.
    Loop(u32, usize),
    /// Address to return to.
    Call(u32),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct State {
    address: u32,
    active: bool,
    /// On the way out of the innermost loop.
    leaving: bool,
    stack: Vec<Entry>,
}

/// When instructions that jump and pop do both.
#[derive(Clone, Copy)]
struct Order {
    else_pops_first: bool,
    jump_pops_always: bool,
}

struct Builder<'a> {
    shader: &'a Shader,
    fragment: bool,
    order: Order,
    /// LOOP_END by the address of the start, and the reverse.
    ends: HashMap<u32, u32>,
    known: HashMap<State, usize>,
    todo: Vec<(usize, State)>,
    nodes: Vec<Node>,
    loops: HashMap<usize, (Option<usize>, Option<usize>)>,
    /// Stack at an address by calls in progress.
    depths: HashMap<(u32, u64), usize>,
}

fn at(address: u32, error: impl AsRef<str>) -> String {
    format!("address {address}: {}", error.as_ref())
}

pub(super) fn build(shader: &Shader, fragment: bool) -> Result<Graph, String> {
    let ends = loop_ends(shader)?;
    let mut first = None;
    for (else_pops_first, jump_pops_always) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let builder = Builder {
            shader,
            fragment,
            order: Order {
                else_pops_first,
                jump_pops_always,
            },
            ends: ends.clone(),
            known: HashMap::new(),
            todo: vec![],
            nodes: vec![],
            loops: HashMap::new(),
            depths: HashMap::new(),
        };
        match builder.run() {
            Ok(graph) => return Ok(graph),
            Err(error) => first = first.or(Some(error)),
        }
    }
    Err(first.unwrap_or_default())
}

fn loop_ends(shader: &Shader) -> Result<HashMap<u32, u32>, String> {
    let mut open = vec![];
    let mut ends = HashMap::new();
    for (address, flow) in shader.flow.iter().enumerate() {
        let address = address as u32;
        let FlowOp::Control(control) = &flow.op else {
            continue;
        };
        match control.op {
            ControlOp::LoopStart | ControlOp::LoopStartDx10 | ControlOp::LoopStartNoIndex => {
                open.push(address);
            }
            ControlOp::LoopEnd => {
                let start = open
                    .pop()
                    .ok_or_else(|| at(address, "LOOP_END without a loop"))?;
                if control.condition != Condition::Active {
                    return Err(at(address, "LOOP_END with a condition"));
                }
                ends.insert(start, address);
            }
            _ => {}
        }
    }
    match open.pop() {
        Some(address) => Err(at(address, "the program ends in a loop")),
        None => Ok(ends),
    }
}

impl Builder<'_> {
    fn run(mut self) -> Result<Graph, String> {
        self.nodes.push(Node {
            address: self.shader.flow.len() as u32,
            leaves: None,
            ends: None,
            next: Next::End,
            join: None,
        });
        let start = State {
            address: 0,
            active: true,
            leaving: false,
            stack: vec![],
        };
        let entry = self.node(Some(start))?;
        while let Some((node, state)) = self.todo.pop() {
            let next = self.expand(node, &state).map_err(|e| {
                if e.starts_with("address") {
                    e
                } else {
                    at(state.address, e)
                }
            })?;
            self.nodes[node].next = next;
        }
        joins(&mut self.nodes);
        Ok(Graph {
            nodes: self.nodes,
            entry,
            loops: self.loops,
        })
    }

    /// The node of a state. Inactive pixels go on until something activates them.
    fn node(&mut self, state: Option<State>) -> Result<usize, String> {
        let Some(mut state) = state else {
            return Ok(END);
        };
        let mut steps = 0;
        loop {
            self.check(&state).map_err(|e| at(state.address, e))?;
            if state.active {
                break;
            }
            steps += 1;
            if steps > NODES {
                return Err(at(state.address, "endless jumps"));
            }
            let address = state.address;
            match self.step(state, false).map_err(|e| at(address, e))? {
                Some(next) => state = next,
                None => return Ok(END),
            }
        }
        if let Some(&node) = self.known.get(&state) {
            return Ok(node);
        }
        let node = self.nodes.len();
        if node >= NODES {
            return Err(at(state.address, "too many ways through the program"));
        }
        let innermost = state.stack.last().copied();
        let of_loop = |address| match innermost {
            Some(Entry::Loop(start, id)) if self.ends.get(&start) == Some(&address) => Some(id),
            _ => None,
        };
        let id = of_loop(state.address);
        if let Some(id) = id {
            let known = self.loops.entry(id).or_default();
            if state.leaving {
                known.1 = Some(node);
            } else {
                known.0 = Some(node);
            }
        }
        self.nodes.push(Node {
            address: state.address,
            leaves: id.filter(|_| state.leaving),
            ends: id.filter(|_| !state.leaving),
            next: Next::End,
            join: None,
        });
        self.known.insert(state.clone(), node);
        self.todo.push((node, state));
        Ok(node)
    }

    /// The stack has the same depth on all ways to an address.
    fn check(&mut self, state: &State) -> Result<(), String> {
        if state.leaving {
            return Ok(());
        }
        // Calls from different places are different ways.
        let calls = state.stack.iter().fold(0u64, |hash, entry| match entry {
            Entry::Call(address) => (hash + 1 + u64::from(*address)).wrapping_mul(0x9e37_79b9),
            _ => hash,
        });
        let depth = state.stack.len();
        match self.depths.insert((state.address, calls), depth) {
            Some(known) if known != depth => {
                Err("stack differs between the ways to this address".into())
            }
            _ => Ok(()),
        }
    }

    fn test(&self, control: &Control, valid: bool) -> Test {
        Test {
            boolean: match control.condition {
                Condition::Boolean => Some((control.constant, true)),
                Condition::NotBoolean => Some((control.constant, false)),
                Condition::Active | Condition::Never => None,
            },
            valid: valid && self.fragment,
        }
    }

    /// Ways on from an active state.
    fn expand(&mut self, node: usize, state: &State) -> Result<Next, String> {
        let to = |builder: &mut Self, pass: bool| {
            let mut next = builder.step(state.clone(), pass)?;
            // The loop is known by its node.
            if let Some(Entry::Loop(start, id)) =
                next.as_mut().and_then(|next| next.stack.last_mut())
                && *id == usize::MAX
            {
                debug_assert_eq!(*start, state.address);
                *id = node;
            }
            builder.node(next)
        };
        if state.leaving {
            return Ok(Next::Go(to(self, true)?));
        }
        let shader = self.shader;
        let flow = shader
            .flow
            .get(state.address as usize)
            .ok_or("the program has no end")?;
        match &flow.op {
            FlowOp::Alu { groups, .. } => {
                if groups.iter().flatten().any(|alu| alu.update_mask) {
                    let (yes, no) = (to(self, true)?, to(self, false)?);
                    return Ok(if yes == no {
                        Next::Go(yes)
                    } else {
                        Next::Mask(yes, no)
                    });
                }
            }
            FlowOp::Control(control) => {
                let test = self.test(control, flow.valid_pixels);
                let plain = test.boolean.is_none() && !test.valid;
                match control.op {
                    ControlOp::LoopEnd => {
                        return Ok(Next::Again(to(self, true)?, to(self, false)?));
                    }
                    // Without an effect on the flow.
                    ControlOp::Nop
                    | ControlOp::WaitAck
                    | ControlOp::Kill
                    | ControlOp::EmitVertex
                    | ControlOp::EmitCutVertex
                    | ControlOp::CutVertex
                    | ControlOp::CallFetchShader => {}
                    _ if control.condition == Condition::Never => {
                        return Ok(Next::Go(to(self, false)?));
                    }
                    ControlOp::LoopStart
                    | ControlOp::LoopStartNoIndex
                    | ControlOp::LoopStartDx10 => {
                        let test = Some(test).filter(|_| !plain);
                        return Ok(Next::Loop(test, to(self, true)?, to(self, false)?));
                    }
                    _ if plain => {}
                    _ => {
                        let (yes, no) = (to(self, true)?, to(self, false)?);
                        return Ok(if yes == no {
                            Next::Go(yes)
                        } else {
                            Next::Test(test, yes, no)
                        });
                    }
                }
            }
            FlowOp::Fetch(_) | FlowOp::Export(_) | FlowOp::Memory(_) => {}
        }
        Ok(Next::Go(to(self, true)?))
    }

    fn pop(state: &mut State, count: u32) -> Result<(), String> {
        for _ in 0..count {
            match state.stack.pop() {
                Some(Entry::Push(active)) => state.active = active,
                Some(_) => return Err("a loop state is popped".into()),
                None => return Err("more values popped than pushed".into()),
            }
        }
        Ok(())
    }

    fn jump(state: &mut State, target: u32) -> Result<(), String> {
        if target < state.address {
            return Err(format!("jump back to {target}"));
        }
        state.address = target;
        Ok(())
    }

    /// `state.address` is behind the LOOP_END, `leaving` or at it afterwards.
    fn leave(&self, state: &mut State, again: bool) -> Result<(), String> {
        let last = state
            .stack
            .iter()
            .rposition(|entry| matches!(entry, Entry::Loop(..)))
            .ok_or("no loop to leave")?;
        if state.stack[last..]
            .iter()
            .any(|entry| matches!(entry, Entry::Call(_)))
        {
            return Err("no loop to leave".into());
        }
        let Entry::Loop(start, _) = state.stack[last] else {
            return Err("no loop to leave".into());
        };
        state.stack.truncate(last + 1);
        state.address = self.ends[&start];
        state.active = true;
        state.leaving = !again;
        Ok(())
    }

    /// One instruction. `pass` is the result of its condition for an active pixel.
    fn step(&self, mut state: State, pass: bool) -> Result<Option<State>, String> {
        let s = &mut state;
        if s.leaving {
            s.leaving = false;
            s.stack.pop();
            let end = s.address;
            s.address += 1;
            return Ok(Some(state).filter(|_| !self.shader.flow[end as usize].end_of_program));
        }
        let here = s.address;
        let flow = self
            .shader
            .flow
            .get(here as usize)
            .ok_or("the program has no end")?;
        let pass = pass && s.active;
        s.address += 1;
        match &flow.op {
            FlowOp::Alu { mode, groups, .. } => {
                let masks = groups.iter().flatten().any(|alu| alu.update_mask);
                if *mode == AluMode::PushBefore || *mode == AluMode::ElseAfter && masks {
                    s.stack.push(Entry::Push(s.active));
                }
                match mode {
                    AluMode::Break | AluMode::Continue => {
                        if !s.stack.iter().any(|e| matches!(e, Entry::Loop(..))) {
                            return Err("no loop to leave".into());
                        }
                        if s.active && !pass {
                            self.leave(s, *mode == AluMode::Continue)?;
                        }
                    }
                    AluMode::ElseAfter => {
                        let Some(Entry::Push(outer)) = s.stack.last() else {
                            return Err("more values popped than pushed".into());
                        };
                        s.active = *outer && !pass;
                    }
                    _ => {
                        s.active = pass;
                        let pops = match mode {
                            AluMode::PopAfter => 1,
                            AluMode::Pop2After => 2,
                            _ => 0,
                        };
                        Self::pop(s, pops)?;
                    }
                }
            }
            FlowOp::Control(control) => self.control(s, here, control, pass)?,
            FlowOp::Fetch(_) | FlowOp::Export(_) | FlowOp::Memory(_) => {}
        }
        let again = matches!(&flow.op, FlowOp::Control(c) if c.op == ControlOp::LoopEnd);
        if flow.end_of_program && !again || state.address == u32::MAX {
            return Ok(None);
        }
        if state.stack.len() > DEPTH {
            return Err("stack too deep".into());
        }
        Ok(Some(state))
    }

    fn control(
        &self,
        s: &mut State,
        here: u32,
        control: &Control,
        pass: bool,
    ) -> Result<(), String> {
        let (target, pops) = (control.target, control.pop);
        // The condition applies to the pixels that are active behind the pop.
        let before = s.active;
        let popped = |s: &mut State| {
            Self::pop(s, pops)?;
            match control.condition {
                _ if before || !s.active => Ok(pass),
                Condition::Active => Ok(true),
                Condition::Never => Ok(false),
                _ => Err("a condition on popped pixels".to_owned()),
            }
        };
        match control.op {
            ControlOp::Nop
            | ControlOp::WaitAck
            | ControlOp::Kill
            | ControlOp::EmitVertex
            | ControlOp::EmitCutVertex
            | ControlOp::CutVertex
            | ControlOp::CallFetchShader => {}
            ControlOp::Jump => {
                if !pass || self.order.jump_pops_always {
                    Self::pop(s, pops)?;
                }
                if !pass {
                    Self::jump(s, target)?;
                }
            }
            ControlOp::PopJump => {
                if !popped(s)? {
                    Self::jump(s, target)?;
                }
            }
            ControlOp::Push => {
                if pass {
                    s.stack.push(Entry::Push(true));
                } else {
                    Self::pop(s, pops)?;
                    Self::jump(s, target)?;
                }
            }
            ControlOp::PushElse => {
                s.stack.push(Entry::Push(s.active));
                s.active &= !pass;
                if !s.active {
                    Self::jump(s, target)?;
                }
            }
            ControlOp::PopPush => {
                let pass = popped(s)?;
                s.stack.push(Entry::Push(s.active));
                s.active = pass;
            }
            ControlOp::PopPushElse => {
                let pass = popped(s)?;
                s.stack.push(Entry::Push(s.active));
                s.active &= !pass;
            }
            ControlOp::Pop => s.active = popped(s)?,
            ControlOp::Else => {
                if self.order.else_pops_first {
                    Self::pop(s, pops)?;
                }
                let Some(Entry::Push(outer)) = s.stack.last() else {
                    return Err("more values popped than pushed".into());
                };
                s.active = *outer && !pass;
                if !s.active {
                    if !self.order.else_pops_first {
                        Self::pop(s, pops)?;
                    }
                    Self::jump(s, target)?;
                }
            }
            ControlOp::LoopStart | ControlOp::LoopStartNoIndex | ControlOp::LoopStartDx10 => {
                if pass {
                    s.stack.push(Entry::Loop(here, usize::MAX));
                } else {
                    s.address = self.ends[&here] + 1;
                    if self.shader.flow[self.ends[&here] as usize].end_of_program {
                        s.address = u32::MAX;
                    }
                }
            }
            ControlOp::LoopEnd => {
                let Some(Entry::Loop(start, _)) = s.stack.last() else {
                    return Err("stack differs between the start and the end of a loop".into());
                };
                if self.ends[start] != here {
                    return Err("loops overlap".into());
                }
                if pass {
                    s.address = start + 1;
                } else {
                    self.leave(s, false)?;
                }
            }
            ControlOp::LoopContinue | ControlOp::LoopBreak => {
                if !s.stack.iter().any(|e| matches!(e, Entry::Loop(..))) {
                    return Err("no loop to leave".into());
                }
                if pass {
                    self.leave(s, control.op == ControlOp::LoopContinue)?;
                }
            }
            ControlOp::Call => {
                let calls = s.stack.iter().filter(|e| matches!(e, Entry::Call(_)));
                if pass && calls.count() + (control.call_count as usize) <= CALLS {
                    s.stack.push(Entry::Call(s.address));
                    s.address = target;
                }
            }
            ControlOp::Return => {
                let call = s.stack.iter().rposition(|e| matches!(e, Entry::Call(_)));
                match call {
                    // A pixel that waits for the end of a branch stays in the subroutine.
                    Some(call) if pass || !s.active && call + 1 == s.stack.len() => {
                        if let Entry::Call(back) = s.stack[call] {
                            s.address = back;
                        }
                        s.stack.truncate(call);
                        s.active = true;
                    }
                    None if pass || !s.active && s.stack.is_empty() => s.address = u32::MAX,
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// Finds the nearest common node of all ways to the end.
fn joins(nodes: &mut [Node]) {
    let count = nodes.len();
    let mut before = vec![vec![]; count];
    for (i, node) in nodes.iter().enumerate() {
        for target in node.next.targets().into_iter().flatten() {
            before[target].push(i);
        }
    }
    // Order of a walk back from the end, each node after the nodes it leads to.
    let mut order = vec![usize::MAX; count];
    let mut done = vec![];
    let mut stack = vec![(END, 0)];
    let mut seen = vec![false; count];
    seen[END] = true;
    while let Some((node, i)) = stack.pop() {
        if let Some(&previous) = before[node].get(i) {
            stack.push((node, i + 1));
            if !std::mem::replace(&mut seen[previous], true) {
                stack.push((previous, 0));
            }
        } else {
            order[node] = done.len();
            done.push(node);
        }
    }
    let mut join: Vec<Option<usize>> = vec![None; count];
    join[END] = Some(END);
    let mut changed = true;
    while changed {
        changed = false;
        for &node in done.iter().rev().skip(1) {
            let mut common: Option<usize> = None;
            for target in nodes[node].next.targets().into_iter().flatten() {
                if join[target].is_none() {
                    continue;
                }
                common = Some(match common {
                    None => target,
                    Some(mut a) => {
                        let mut b = target;
                        while a != b {
                            while order[a] < order[b] {
                                a = join[a].unwrap_or(END);
                            }
                            while order[b] < order[a] {
                                b = join[b].unwrap_or(END);
                            }
                        }
                        a
                    }
                });
            }
            if common.is_some() && join[node] != common {
                join[node] = common;
                changed = true;
            }
        }
    }
    for (node, join) in nodes.iter_mut().zip(join) {
        node.join = join;
    }
}

impl Graph {
    /// All nodes but the end, each one after those that lead to it as far as loops allow.
    pub(super) fn order(&self) -> Vec<usize> {
        let mut order = vec![];
        let mut seen = vec![false; self.nodes.len()];
        seen[END] = true;
        let mut stack = vec![(self.entry, 0)];
        if !std::mem::replace(&mut seen[self.entry], true) {
            while let Some((node, i)) = stack.pop() {
                match self.nodes[node].next.targets().get(i) {
                    Some(next) => {
                        stack.push((node, i + 1));
                        if let Some(next) = next
                            && !std::mem::replace(&mut seen[*next], true)
                        {
                            stack.push((*next, 0));
                        }
                    }
                    None => order.push(node),
                }
            }
        }
        order.reverse();
        order
    }
}
