//! Global value numbering, jump threading and loop hoisting of loads
//! (docs/design/REGALLOC-V2.md, section "Optimiser").
//!
//! The IR is not SSA: a temp may be written many times. Each temp has a
//! *current value number* while the pass walks the dominator tree;
//! writing a temp gives it a new number, and entering a join block
//! forgets every temp written on some path between the block's
//! immediate dominator and the block. An expression over value numbers
//! always means the same value, so the expression table is never
//! invalidated: what changes is which temps still *hold* a number.
//!
//! Memory is two version counters that take part in the keys of loads:
//!
//! * `elem`: Vec elements. Bumped by every write.
//! * `heap`: everything else. Not bumped by a store whose address is
//!   known to be a Vec element: such a store cannot change a Vec's
//!   length, nor what a live reference parameter or a stack slot holds
//!   (the borrow checker rejects a program where they overlap).

use crate::ir::{IrBinOp, IrFn, IrInstr, IrTy, IrUnOp, LabelId, SimdOp, Temp};
use crate::opt::{const_binop, defs, is_barrier, label_positions, map_uses, uses};
use std::collections::HashMap;

type Vn = u32;

/// Past this many blocks a join forgets everything (compile time).
const MAX_BLOCKS: usize = 6000;

pub struct Block {
    pub start: usize,
    pub end: usize,
    pub preds: Vec<usize>,
    pub succs: Vec<usize>,
}

fn is_jump_end(ins: &IrInstr) -> bool {
    matches!(
        ins,
        IrInstr::Jump { .. }
            | IrInstr::JumpIf { .. }
            | IrInstr::JumpIfNot { .. }
            | IrInstr::Return { .. }
            | IrInstr::Exit { .. }
    )
}

pub fn blocks_of(instrs: &[IrInstr]) -> Vec<Block> {
    let mut blocks: Vec<Block> = Vec::new();
    let mut start = 0;
    for i in 0..instrs.len() {
        let next_label = matches!(instrs.get(i + 1), Some(IrInstr::Label(_)))
            && !matches!(instrs[i], IrInstr::Label(_));
        if is_jump_end(&instrs[i]) || next_label || i + 1 == instrs.len() {
            blocks.push(Block {
                start,
                end: i + 1,
                preds: Vec::new(),
                succs: Vec::new(),
            });
            start = i + 1;
        }
    }
    let mut at: HashMap<LabelId, usize> = HashMap::new();
    for (b, bl) in blocks.iter().enumerate() {
        for ins in &instrs[bl.start..bl.end] {
            if let IrInstr::Label(l) = ins {
                at.insert(*l, b);
            }
        }
    }
    for b in 0..blocks.len() {
        let mut succs = Vec::new();
        let last = &instrs[blocks[b].end - 1];
        if let IrInstr::Jump { label }
        | IrInstr::JumpIf { label, .. }
        | IrInstr::JumpIfNot { label, .. } = last
        {
            if let Some(t) = at.get(label) {
                succs.push(*t);
            }
        }
        if !matches!(
            last,
            IrInstr::Jump { .. } | IrInstr::Return { .. } | IrInstr::Exit { .. }
        ) && b + 1 < blocks.len()
            && !succs.contains(&(b + 1))
        {
            succs.push(b + 1);
        }
        for s in &succs {
            blocks[*s].preds.push(b);
        }
        blocks[b].succs = succs;
    }
    blocks
}

const NO: usize = usize::MAX;

/// Immediate dominators (Cooper, Harvey, Kennedy); `NO` = unreachable.
fn dominators(blocks: &[Block]) -> Vec<usize> {
    let n = blocks.len();
    let mut order = Vec::new();
    let mut num = vec![NO; n];
    let mut seen = vec![false; n];
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        if let Some(&s) = blocks[b].succs.get(k) {
            top.1 += 1;
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            num[b] = order.len();
            order.push(b);
            stack.pop();
        }
    }
    let mut idom = vec![NO; n];
    idom[0] = 0;
    loop {
        let mut changed = false;
        for &b in order.iter().rev().filter(|b| **b != 0) {
            let mut new = NO;
            for &p in &blocks[b].preds {
                if idom[p] == NO {
                    continue;
                }
                if new == NO {
                    new = p;
                    continue;
                }
                let (mut x, mut y) = (p, new);
                while x != y {
                    while num[x] < num[y] {
                        x = idom[x];
                    }
                    while num[y] < num[x] {
                        y = idom[y];
                    }
                }
                new = x;
            }
            if new != idom[b] {
                idom[b] = new;
                changed = true;
            }
        }
        if !changed {
            return idom;
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Const(i64),
    Float(u64),
    Bin(u64, Vn, Vn),
    Un(u64, Vn),
    Conv(u8, Vn),
    AddrOf(Temp),
    /// base, offset, memory version
    Load(Vn, i64, u32),
    /// kind, operand, memory version
    Read(u8, Vn, u32),
    /// kind, base, index, memory version (or array length)
    Index(u8, Vn, Vn, u64),
}

#[derive(Clone, Default)]
struct Val {
    konst: Option<i64>,
    /// Address of (or into) a Vec's elements.
    elem: bool,
    /// Pointer that is a reference parameter or a stack address.
    rooted: bool,
    holders: Vec<Temp>,
}

enum Undo {
    Vn(Temp, (Vn, u32)),
    Mem(u32, u32),
    Fact(Vn, Option<i64>),
}

/// Temps whose slot can be read or written through a pointer.
fn unstable_temps(f: &IrFn) -> Vec<bool> {
    let n = f.ntemps as usize + 1;
    let mut u = vec![false; n];
    let mut mark = |t: Temp, len: u32| {
        for k in t..t + len {
            if let Some(x) = u.get_mut(k as usize) {
                *x = true;
            }
        }
    };
    for (b, len) in &f.multi {
        mark(*b, *len);
    }
    let mut buf = Vec::new();
    for ins in &f.instrs {
        match ins {
            IrInstr::AddrOf { src, .. } => mark(*src, 1),
            IrInstr::IndexAddr { base, len, .. } => mark(*base, *len as u32),
            IrInstr::SliceOfArray { data, .. } => mark(*data, 1),
            IrInstr::Simd { .. } => {
                buf.clear();
                defs(ins, &mut buf);
                for t in &buf {
                    mark(*t, 1);
                }
            }
            IrInstr::Asm { .. } => {
                buf.clear();
                uses(ins, &mut buf);
                for t in &buf {
                    mark(*t, 1);
                }
            }
            _ => {}
        }
    }
    u
}

fn negated(op: IrBinOp) -> Option<IrBinOp> {
    Some(match op {
        IrBinOp::Eq => IrBinOp::Ne,
        IrBinOp::Ne => IrBinOp::Eq,
        IrBinOp::Lt => IrBinOp::Ge,
        IrBinOp::Ge => IrBinOp::Lt,
        IrBinOp::Le => IrBinOp::Gt,
        IrBinOp::Gt => IrBinOp::Le,
        _ => return None,
    })
}

struct Gvn {
    cur: Vec<(Vn, u32)>,
    unstable: Vec<bool>,
    vals: Vec<Val>,
    exprs: HashMap<Key, Vn>,
    facts: HashMap<Vn, i64>,
    elem: u32,
    heap: u32,
    version: u32,
    undo: Vec<Undo>,
    /// Temps written once, by a `Const`.
    const_temp: Vec<bool>,
    const_homes: HashMap<Vn, Vec<Temp>>,
}

impl Gvn {
    fn fresh(&mut self) -> Vn {
        self.vals.push(Val::default());
        self.vals.len() as Vn - 1
    }

    fn set(&mut self, t: Temp, v: Vn) {
        let i = t as usize;
        self.undo.push(Undo::Vn(t, self.cur[i]));
        self.cur[i] = (v, self.heap);
        if self.unstable[i] || v == 0 {
            return;
        }
        if self.const_temp[i] {
            self.const_homes.entry(v).or_default().push(t);
        }
        let h = &mut self.vals[v as usize].holders;
        if !h.contains(&t) && h.len() < 24 {
            h.push(t);
        }
    }

    /// Value number `t` holds now.
    fn get(&mut self, t: Temp) -> Vn {
        let (v, at) = self.cur[t as usize];
        if v != 0 && (!self.unstable[t as usize] || at == self.heap) {
            return v;
        }
        let v = self.fresh();
        self.set(t, v);
        v
    }

    fn holds(&self, t: Temp, v: Vn) -> bool {
        !self.unstable[t as usize] && self.cur[t as usize].0 == v
    }

    fn holder(&self, v: Vn) -> Option<Temp> {
        self.vals[v as usize].holders.iter().copied().find(|t| self.holds(*t, v))
    }

    fn konst(&self, v: Vn) -> Option<i64> {
        self.vals[v as usize].konst.or_else(|| self.facts.get(&v).copied())
    }

    fn write(&mut self, elem_only: bool) {
        self.undo.push(Undo::Mem(self.elem, self.heap));
        self.version += 1;
        self.elem = self.version;
        if !elem_only {
            self.heap = self.version;
        }
    }

    fn learn(&mut self, v: Vn, val: i64) {
        let old = self.facts.insert(v, val);
        self.undo.push(Undo::Fact(v, old));
    }

    fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop() {
                Some(Undo::Vn(t, old)) => self.cur[t as usize] = old,
                Some(Undo::Mem(e, h)) => {
                    self.elem = e;
                    self.heap = h;
                }
                Some(Undo::Fact(v, Some(old))) => {
                    self.facts.insert(v, old);
                }
                Some(Undo::Fact(v, None)) => {
                    self.facts.remove(&v);
                }
                None => {}
            }
        }
    }

    /// The memory version a load through address `v` depends on.
    fn load_version(&self, v: Vn) -> u32 {
        let a = &self.vals[v as usize];
        if a.rooted && !a.elem {
            self.heap
        } else {
            self.elem
        }
    }

    fn bin_key(&self, op: IrBinOp, a: Vn, b: Vn) -> Key {
        use IrBinOp::*;
        let swap = matches!(op, Add | Mul | BitAnd | BitOr | BitXor | Eq | Ne) && b < a;
        let (a, b) = if swap { (b, a) } else { (a, b) };
        Key::Bin(op as u64, a, b)
    }

    fn key(&mut self, ins: &IrInstr) -> Option<Key> {
        use IrBinOp::*;
        Some(match ins {
            IrInstr::Const { val, .. } => Key::Const(*val),
            IrInstr::FloatConst { bits, .. } => Key::Float(*bits),
            IrInstr::Bin { op, lhs, rhs, .. } if !matches!(op, StrEq | StrNe | StrCmp) => {
                let (a, b) = (self.get(*lhs), self.get(*rhs));
                self.bin_key(*op, a, b)
            }
            IrInstr::Un { op, src, .. } => Key::Un(*op as u64, self.get(*src)),
            IrInstr::IntToFloat { src, .. } => Key::Conv(0, self.get(*src)),
            IrInstr::FloatToInt { src, .. } => Key::Conv(1, self.get(*src)),
            IrInstr::FloatToFloat { src, .. } => Key::Conv(2, self.get(*src)),
            IrInstr::FloatToBits32 { src, .. } => Key::Conv(3, self.get(*src)),
            IrInstr::Bits32ToFloat { src, .. } => Key::Conv(4, self.get(*src)),
            IrInstr::AddrOf { src, .. } => Key::AddrOf(*src),
            IrInstr::Load { addr, .. } => {
                let a = self.get(*addr);
                Key::Load(a, 0, self.load_version(a))
            }
            IrInstr::LoadOff { base, offset, .. } => {
                let a = self.get(*base);
                Key::Load(a, *offset, self.load_version(a))
            }
            IrInstr::VecData { src, .. } => Key::Conv(3, self.get(*src)),
            IrInstr::VecLen { src, .. } => Key::Read(0, self.get(*src), self.heap),
            IrInstr::StrLen { src, .. } => Key::Read(1, self.get(*src), self.elem),
            IrInstr::SliceLen { src, .. } => Key::Read(2, self.get(*src), self.elem),
            IrInstr::SliceData { src, .. } => Key::Read(3, self.get(*src), self.elem),
            IrInstr::EnumTag { src, .. } => Key::Read(4, self.get(*src), self.elem),
            IrInstr::EnumPayload { src, .. } => Key::Read(5, self.get(*src), self.elem),
            IrInstr::VecIndexAddr { base, index, .. } => {
                Key::Index(0, self.get(*base), self.get(*index), self.heap as u64)
            }
            IrInstr::SliceIndexAddr { base, index, .. } => {
                Key::Index(1, self.get(*base), self.get(*index), self.elem as u64)
            }
            IrInstr::IndexAddr { base, index, len, .. } => {
                Key::Index(2, *base, self.get(*index), *len as u64)
            }
            _ => return None,
        })
    }

    /// Constant a pure operation gives for operands known here.
    fn fold(&mut self, ins: &IrInstr) -> Option<i64> {
        match ins {
            IrInstr::Bin { op, lhs, rhs, .. } => {
                let (a, b) = (self.get(*lhs), self.get(*rhs));
                if let (Some(x), Some(y)) = (self.konst(a), self.konst(b)) {
                    return const_binop(*op, x, y);
                }
                let not = negated(*op)?;
                let v = *self.exprs.get(&self.bin_key(not, a, b))?;
                Some(1 - self.konst(v)?)
            }
            IrInstr::Un { op, src, .. } => {
                let v = self.get(*src);
                let x = self.konst(v)?;
                match op {
                    IrUnOp::Neg => Some(x.wrapping_neg()),
                    IrUnOp::NotBool => Some((x == 0) as i64),
                    IrUnOp::NotInt => Some(!x),
                    IrUnOp::NegFloat => None,
                }
            }
            _ => None,
        }
    }

    /// Rewrites `ins` and records what it does. `None`: remove it.
    fn step(&mut self, ins: &mut IrInstr) -> Option<()> {
        // Operands: read the oldest temp that still holds the value.
        let mut buf = Vec::new();
        uses(ins, &mut buf);
        let mut better: Vec<(Temp, Temp)> = Vec::new();
        for t in &buf {
            let v = self.get(*t);
            let h = if self.vals[v as usize].konst.is_some() {
                if self.const_temp[*t as usize] {
                    None
                } else {
                    let homes = self.const_homes.get(&v);
                    homes.and_then(|h| h.iter().rev().take(8).copied().find(|t| self.holds(*t, v)))
                }
            } else {
                self.holder(v)
            };
            if let Some(h) = h {
                if h != *t {
                    better.push((*t, h));
                }
            }
        }
        if !better.is_empty() {
            map_uses(ins, &|t| {
                better.iter().find(|(from, _)| *from == t).map_or(t, |(_, to)| *to)
            });
        }
        // Branches on a value known here.
        let cond = match ins {
            IrInstr::JumpIf { cond, label } => Some((*cond, *label, true)),
            IrInstr::JumpIfNot { cond, label } => Some((*cond, *label, false)),
            _ => None,
        };
        if let Some((cond, label, when)) = cond {
            let v = self.get(cond);
            if let Some(k) = self.konst(v) {
                if (k != 0) != when {
                    return None;
                }
                *ins = IrInstr::Jump { label };
            }
            return Some(());
        }
        if let IrInstr::Copy { dest, src } = ins {
            let v = self.get(*src);
            if self.cur[*dest as usize].0 == v && self.holds(*dest, v) {
                return None;
            }
            self.define(*dest, v);
            return Some(());
        }
        buf.clear();
        defs(ins, &mut buf);
        if let Some(k) = self.fold(ins) {
            *ins = IrInstr::Const { dest: buf[0], val: k };
        }
        if let Some(key) = self.key(ins) {
            let dest = buf[0];
            if let Some(&v) = self.exprs.get(&key) {
                let k = if matches!(ins, IrInstr::FloatConst { .. }) { None } else { self.konst(v) };
                if let Some(val) = k {
                    *ins = IrInstr::Const { dest, val };
                    let v = self.const_vn(val);
                    self.define(dest, v);
                } else {
                    if let Some(h) = self.holder(v) {
                        if h == dest {
                            return None;
                        }
                        if !matches!(ins, IrInstr::FloatConst { .. }) {
                            *ins = IrInstr::Copy { dest, src: h };
                        }
                    }
                    self.define(dest, v);
                }
                return Some(());
            }
            let v = self.fresh();
            let info = self.describe(ins);
            self.vals[v as usize] = info;
            self.exprs.insert(key, v);
            self.define(dest, v);
            return Some(());
        }
        // Writes.
        let stored = match ins {
            IrInstr::Store { addr, src } => Some((*addr, 0, Some(*src))),
            IrInstr::StoreOff { base, offset, src } => Some((*base, *offset, Some(*src))),
            IrInstr::Simd { op: SimdOp::Store, b, .. } => Some((*b, 0, None)),
            _ => None,
        };
        if let Some((addr, offset, src)) = stored {
            let a = self.get(addr);
            let v = src.map(|s| self.get(s));
            self.write(self.vals[a as usize].elem);
            if let Some(v) = v {
                let key = Key::Load(a, offset, self.load_version(a));
                self.exprs.insert(key, v);
            }
            return Some(());
        }
        if is_barrier(ins) {
            self.write(false);
        }
        for t in buf {
            let v = self.fresh();
            self.define(t, v);
        }
        Some(())
    }

    fn const_vn(&mut self, val: i64) -> Vn {
        if let Some(&v) = self.exprs.get(&Key::Const(val)) {
            return v;
        }
        let v = self.fresh();
        self.vals[v as usize].konst = Some(val);
        self.exprs.insert(Key::Const(val), v);
        v
    }

    fn define(&mut self, t: Temp, v: Vn) {
        if self.unstable[t as usize] {
            // A pointer to this slot now reads something else.
            self.write(false);
        }
        self.set(t, v);
    }

    fn describe(&mut self, ins: &IrInstr) -> Val {
        let mut val = Val::default();
        match ins {
            IrInstr::Const { val: k, .. } => val.konst = Some(*k),
            IrInstr::VecData { .. } | IrInstr::VecIndexAddr { .. } => val.elem = true,
            IrInstr::AddrOf { .. } => val.rooted = true,
            IrInstr::Bin { op: IrBinOp::Add | IrBinOp::Sub, lhs, rhs, .. } => {
                let (a, b) = (self.get(*lhs), self.get(*rhs));
                val.elem = self.vals[a as usize].elem || self.vals[b as usize].elem;
            }
            _ => {}
        }
        val
    }
}

/// Temps defined and memory written by a block.
struct Effects {
    defs: Vec<Temp>,
    elem: bool,
    heap: bool,
}

pub fn run(f: &mut IrFn, next_label: &mut LabelId) {
    if f.instrs.is_empty() {
        return;
    }
    let blocks = blocks_of(&f.instrs);
    let idom = dominators(&blocks);
    let n = f.ntemps as usize + 1;
    let unstable = unstable_temps(f);
    let mut ndefs = vec![0u32; n];
    let mut by_const = vec![false; n];
    let mut elem_addr = vec![false; n];
    let mut buf = Vec::new();
    for t in f.param_temps.iter().chain(f.ret_ptr_temp.iter()) {
        ndefs[*t as usize] += 1;
    }
    for ins in &f.instrs {
        buf.clear();
        defs(ins, &mut buf);
        for t in &buf {
            ndefs[*t as usize] += 1;
        }
        match ins {
            IrInstr::Const { dest, .. } => by_const[*dest as usize] = true,
            IrInstr::VecIndexAddr { dest, .. } | IrInstr::VecData { dest, .. } => {
                elem_addr[*dest as usize] = true
            }
            _ => {}
        }
    }
    for t in 0..n {
        let once = ndefs[t] == 1 && !unstable[t];
        by_const[t] &= once;
        elem_addr[t] &= once;
    }
    let effects: Vec<Effects> = blocks
        .iter()
        .map(|b| {
            let mut e = Effects { defs: Vec::new(), elem: false, heap: false };
            for ins in &f.instrs[b.start..b.end] {
                let from = e.defs.len();
                defs(ins, &mut e.defs);
                e.heap |= e.defs[from..].iter().any(|t| unstable[*t as usize]);
                match ins {
                    IrInstr::Store { addr: a, .. }
                    | IrInstr::StoreOff { base: a, .. }
                    | IrInstr::Simd { op: SimdOp::Store, b: a, .. }
                        if elem_addr[*a as usize] =>
                    {
                        e.elem = true
                    }
                    _ if is_barrier(ins) => e.heap = true,
                    _ => {}
                }
            }
            e.defs.sort_unstable();
            e.defs.dedup();
            e
        })
        .collect();
    let mut children = vec![Vec::new(); blocks.len()];
    for b in 1..blocks.len() {
        if idom[b] != NO {
            children[idom[b]].push(b);
        }
    }
    let mut g = Gvn {
        cur: vec![(0, 0); n],
        unstable,
        vals: vec![Val::default()],
        exprs: HashMap::new(),
        facts: HashMap::new(),
        elem: 1,
        heap: 1,
        version: 1,
        undo: Vec::new(),
        const_temp: by_const,
        const_homes: HashMap::new(),
    };
    for ((_, ty), t) in f.params.iter().zip(&f.param_temps) {
        let v = g.fresh();
        g.vals[v as usize].rooted = matches!(ty, IrTy::Ptr(_));
        g.set(*t, v);
    }
    if let Some(t) = f.ret_ptr_temp {
        let v = g.fresh();
        g.vals[v as usize].rooted = true;
        g.set(t, v);
    }
    // First real instruction of the block a label starts: a jump on `t`?
    let labels = label_positions(&f.instrs);
    let test_at = |instrs: &[IrInstr], label: LabelId| -> Option<(usize, Temp, bool, LabelId)> {
        let mut p = *labels.get(&label)?;
        while matches!(instrs.get(p), Some(IrInstr::Label(_))) {
            p += 1;
        }
        match instrs.get(p)? {
            IrInstr::JumpIf { cond, label } => Some((p, *cond, true, *label)),
            IrInstr::JumpIfNot { cond, label } => Some((p, *cond, false, *label)),
            _ => None,
        }
    };
    let original = f.instrs.clone();
    let mut dead = vec![false; f.instrs.len()];
    let mut label_before: HashMap<usize, LabelId> = HashMap::new();
    let mut jump_before: HashMap<usize, LabelId> = HashMap::new();
    let mut seen = vec![NO; blocks.len()];
    let mut stack: Vec<(usize, Option<usize>)> = vec![(0, None)];
    while let Some((b, mark)) = stack.pop() {
        if let Some(mark) = mark {
            g.rollback(mark);
            continue;
        }
        stack.push((b, Some(g.undo.len())));
        let bl = &blocks[b];
        if b != 0 || !bl.preds.is_empty() {
            let d = idom[b];
            if b != 0 && bl.preds.len() == 1 {
                // What the branch that leads here tells.
                let p = &blocks[d];
                let known = match &original[p.end - 1] {
                    IrInstr::JumpIf { cond, .. } => Some((*cond, d + 1 != b)),
                    IrInstr::JumpIfNot { cond, .. } => Some((*cond, d + 1 == b)),
                    _ => None,
                };
                if let (Some((c, taken)), 2) = (known, p.succs.len()) {
                    let v = g.get(c);
                    g.learn(v, taken as i64);
                }
            } else {
                // Forget what the paths from the dominator change.
                let (mut elem, mut heap) = (false, false);
                let all = blocks.len() > MAX_BLOCKS;
                let mut todo: Vec<usize> = bl.preds.clone();
                if all {
                    todo.clear();
                    heap = true;
                    for t in 0..n as Temp {
                        g.set(t, 0);
                    }
                }
                while let Some(x) = todo.pop() {
                    if (x == d && b != 0) || seen[x] == b || idom[x] == NO {
                        continue;
                    }
                    seen[x] = b;
                    for t in &effects[x].defs {
                        if g.cur[*t as usize].0 != 0 {
                            g.set(*t, 0);
                        }
                    }
                    elem |= effects[x].elem;
                    heap |= effects[x].heap;
                    todo.extend(&blocks[x].preds);
                }
                if elem || heap {
                    g.write(!heap);
                }
            }
        }
        for i in bl.start..bl.end {
            if g.step(&mut f.instrs[i]).is_none() {
                dead[i] = true;
            }
        }
        // Edges into a block that only tests a value known here go
        // straight to where the test leads.
        let last = bl.end - 1;
        let mut through = |g: &mut Gvn, label: LabelId| -> Option<LabelId> {
            let (p, c, when, to) = test_at(&original, label)?;
            let v = g.get(c);
            let k = g.konst(v)?;
            if (k != 0) == when {
                return Some(to);
            }
            if let Some(IrInstr::Label(l)) = original.get(p + 1) {
                return Some(*l);
            }
            let l = *label_before.entry(p + 1).or_insert_with(|| {
                *next_label += 1;
                *next_label - 1
            });
            Some(l)
        };
        if dead[last] || !is_jump_end(&f.instrs[last]) {
            if let Some(IrInstr::Label(l)) = original.get(bl.end) {
                if let Some(to) = through(&mut g, *l) {
                    jump_before.insert(bl.end, to);
                }
            }
        } else if let IrInstr::Jump { label }
        | IrInstr::JumpIf { label, .. }
        | IrInstr::JumpIfNot { label, .. } = &f.instrs[last]
        {
            // Not for the jump's own condition: that edge is known
            // only where it is taken.
            if let Some(to) = through(&mut g, *label) {
                if let IrInstr::Jump { label }
                | IrInstr::JumpIf { label, .. }
                | IrInstr::JumpIfNot { label, .. } = &mut f.instrs[last]
                {
                    *label = to;
                }
            }
        }
        for c in &children[b] {
            stack.push((*c, None));
        }
    }
    let old = std::mem::take(&mut f.instrs);
    f.instrs.reserve(old.len() + 8);
    for (i, ins) in old.into_iter().enumerate() {
        if let Some(l) = jump_before.get(&i) {
            f.instrs.push(IrInstr::Jump { label: *l });
        }
        if let Some(l) = label_before.get(&i) {
            f.instrs.push(IrInstr::Label(*l));
        }
        if !dead[i] {
            f.instrs.push(ins);
        }
    }
    if let Some(l) = label_before.get(&original.len()) {
        f.instrs.push(IrInstr::Label(*l));
    }
}

/// Is `t` (through single-definition copies) a reference parameter or a
/// stack address? Loads through it cannot fault.
fn rooted_temps(f: &IrFn, ndefs: &[u32]) -> Vec<bool> {
    let mut r = vec![false; ndefs.len()];
    for ((_, ty), t) in f.params.iter().zip(&f.param_temps) {
        r[*t as usize] = matches!(ty, IrTy::Ptr(_));
    }
    if let Some(t) = f.ret_ptr_temp {
        r[t as usize] = true;
    }
    for ins in &f.instrs {
        match ins {
            IrInstr::AddrOf { dest, .. } => r[*dest as usize] = true,
            IrInstr::Copy { dest, src } => r[*dest as usize] = r[*src as usize],
            _ => {}
        }
    }
    for (t, d) in ndefs.iter().enumerate() {
        r[t] &= *d == 1;
    }
    r
}

/// Moves loads through references that nothing in the loop can change,
/// and arithmetic on loop-invariant values that every iteration runs,
/// in front of the loop. (`opt::licm` handles only the straight-line
/// start of a loop body.)
pub fn hoist(f: &mut IrFn) {
    let labels = label_positions(&f.instrs);
    let mut loops: Vec<(usize, usize, LabelId)> = Vec::new();
    for (i, ins) in f.instrs.iter().enumerate() {
        if let IrInstr::Jump { label } | IrInstr::JumpIf { label, .. } | IrInstr::JumpIfNot { label, .. } = ins {
            match labels.get(label) {
                Some(&h) if h > 0 && h < i => match loops.iter_mut().find(|l| l.0 == h) {
                    Some(l) => l.1 = l.1.max(i),
                    None => loops.push((h, i, *label)),
                },
                _ => {}
            }
        }
    }
    if loops.is_empty() {
        return;
    }
    let n = f.ntemps as usize + 1;
    let unstable = unstable_temps(f);
    let mut ndefs = vec![0u32; n];
    let mut elem_addr = vec![false; n];
    let mut buf = Vec::new();
    for t in f.param_temps.iter().chain(f.ret_ptr_temp.iter()) {
        ndefs[*t as usize] += 1;
    }
    for ins in &f.instrs {
        buf.clear();
        defs(ins, &mut buf);
        for t in &buf {
            ndefs[*t as usize] += 1;
        }
        if let IrInstr::VecIndexAddr { dest, .. } | IrInstr::VecData { dest, .. } = ins {
            elem_addr[*dest as usize] = true;
        }
    }
    let rooted = rooted_temps(f, &ndefs);
    loops.sort_by_key(|l| std::cmp::Reverse(l.0));
    // In which loop (by index) a temp is written.
    let mut written = vec![NO; n];
    for (which, (head, back, hlabel)) in loops.into_iter().enumerate() {
        if matches!(
            f.instrs[head - 1],
            IrInstr::Jump { .. } | IrInstr::Return { .. } | IrInstr::Exit { .. }
        ) {
            continue;
        }
        let mut inside: Vec<LabelId> = Vec::new();
        let mut heap = false;
        for ins in &f.instrs[head..=back] {
            if let IrInstr::Label(l) = ins {
                inside.push(*l);
            }
            buf.clear();
            defs(ins, &mut buf);
            for t in &buf {
                written[*t as usize] = which;
                heap |= unstable[*t as usize];
            }
            match ins {
                IrInstr::Store { addr: a, .. }
                | IrInstr::StoreOff { base: a, .. }
                | IrInstr::Simd { op: SimdOp::Store, b: a, .. }
                    if elem_addr[*a as usize] && ndefs[*a as usize] == 1 => {}
                _ => heap |= is_barrier(ins),
            }
        }
        debug_assert!(inside.contains(&hlabel));
        inside.sort_unstable();
        let entered = f.instrs.iter().enumerate().any(|(p, ins)| {
            !(head..=back).contains(&p)
                && matches!(ins,
                    IrInstr::Jump { label }
                    | IrInstr::JumpIf { label, .. }
                    | IrInstr::JumpIfNot { label, .. }
                    if inside.binary_search(label).is_ok())
        });
        if entered {
            continue;
        }
        // Instructions every iteration runs: worked out when needed.
        let mut always: Option<Vec<bool>> = None;
        let mut take: Vec<usize> = Vec::new();
        for i in head..=back {
            let ins = &f.instrs[i];
            let load = match ins {
                IrInstr::Load { addr: a, .. } | IrInstr::LoadOff { base: a, .. } => {
                    !heap && rooted[*a as usize]
                }
                _ => false,
            };
            let pure = match ins {
                IrInstr::Bin { op, .. } => matches!(
                    op,
                    IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::Mul
                        | IrBinOp::Shl
                        | IrBinOp::Shr
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                ),
                IrInstr::VecData { .. } => true,
                _ => false,
            };
            if !load && !pure {
                continue;
            }
            buf.clear();
            defs(ins, &mut buf);
            let dest = buf[0] as usize;
            if ndefs[dest] != 1 || unstable[dest] {
                continue;
            }
            buf.clear();
            uses(ins, &mut buf);
            if buf.iter().any(|t| written[*t as usize] == which || (heap && unstable[*t as usize])) {
                continue;
            }
            if pure {
                let every = always.get_or_insert_with(|| {
                    let blocks = blocks_of(&f.instrs);
                    let idom = dominators(&blocks);
                    let at = |p: usize| blocks.partition_point(|b| b.end <= p);
                    let h = at(head);
                    let mut on: Vec<bool> = vec![true; blocks.len()];
                    for (b, bl) in blocks.iter().enumerate() {
                        let latch = bl.end - 1;
                        if !(head..=back).contains(&latch) || idom[b] == NO || !bl.succs.contains(&h) {
                            continue;
                        }
                        let mut doms = vec![false; blocks.len()];
                        let mut x = b;
                        while x != h && x != 0 {
                            doms[x] = true;
                            x = idom[x];
                        }
                        doms[h] = true;
                        for (o, d) in on.iter_mut().zip(doms) {
                            *o &= d;
                        }
                    }
                    let mut run = vec![false; f.instrs.len()];
                    for (b, bl) in blocks.iter().enumerate() {
                        run[bl.start..bl.end].fill(on[b]);
                    }
                    run
                });
                if !every[i] {
                    continue;
                }
            }
            written[dest] = NO;
            take.push(i);
        }
        if take.is_empty() {
            continue;
        }
        let moved: Vec<IrInstr> = take.iter().map(|i| f.instrs[*i].clone()).collect();
        for i in take.iter().rev() {
            f.instrs.remove(*i);
        }
        f.instrs.splice(head..head, moved);
    }
}
