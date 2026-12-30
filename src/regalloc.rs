//! Priority-based register allocation for scalar temps, used by the
//! direct ELF/PE emitter (`elf.rs`); design in docs/design/REGALLOC-V2.md.
//! The Ferra-written compiler still has the older linear scan
//! (`ferra-src-clean/codegen_regalloc.fer`, Linux target);
//! `--emit-asm` and arm64 keep one stack slot per temp.
//! `FERRA_NO_REGALLOC=1` turns it off (this compiler only).
//!
//! A temp is *pinned* (stays in its stack slot) when some
//! instruction reaches it through memory: an `AddrOf` source, an
//! `IndexAddr` base, anything in a `fresh_temps` run (`IrFn::multi`:
//! arrays/structs/tuples addressed through pointers), SIMD/float ops
//! (read the slot directly), and every temp of a function with `Asm`.
//!
//! Everything else is described by the exact ranges where it is live
//! and gets a register whose ranges do not overlap, best gain first.
//! Ferra functions save the callee-saved registers they use, so only
//! `VOLATILE` ones are lost over a call, and only those the callee
//! (or something it calls) writes: `Clobbers`. Runtime helpers may
//! change every register. A temp whose register is lost is stored to
//! its home slot before and reloaded after (`Plan::before/after`),
//! skipping stores of an unchanged value and reloads nobody reads.

use crate::ir::{IrBinOp, IrFn, IrInstr, IrUnOp, LabelId, Temp};
use crate::opt::{defs, uses};
use std::collections::HashMap;

pub const NONE: u8 = 255;
/// RBX, R12..R15: callee-saved on SysV and Win64.
pub const REGS: [u8; 5] = [3, 12, 13, 14, 15];
/// RSI, RDI, R8..R11: no inline instruction uses them as scratch
/// (those are RAX/RDX, some RCX), a call may destroy them; never
/// saved. RCX is only given to ranges free of the instructions that
/// change it, see `keeps_rcx`.
pub const VOLATILE: [u8; 7] = [6, 7, 8, 9, 10, 11, RCX];
const RCX: u8 = 1;
/// Registers of the first six arguments, in order. RDX is scratch and
/// never holds a temp.
const ARGS: [u8; 6] = [7, 6, 2, 1, 8, 9];
/// Set of registers, one bit per register number.
pub type RegSet = u16;
pub const ALL_REGS: RegSet = 0xffff;

#[derive(Default)]
pub struct Plan {
    /// Per temp: register number, or `NONE` for the stack slot.
    pub ra: Vec<u8>,
    /// Instruction index -> registers to store to the home slot of
    /// their temp right before it / to load back right after it.
    pub before: HashMap<usize, Vec<(Temp, u8)>>,
    pub after: HashMap<usize, Vec<(Temp, u8)>>,
    /// Temps written once whose value is also kept in the home slot
    /// from that write on (cheaper than a store before each call).
    pub home: Vec<bool>,
    /// Parameters nothing reads: not stored on entry.
    pub dead_params: Vec<Temp>,
    /// Callee-saved registers used by this function (to save/restore).
    pub used: Vec<u8>,
    /// Volatile registers this function may change.
    pub clobbered: RegSet,
}

/// Emission shortcuts decided before allocation (v4.12), so that
/// allocation sees the accesses that are really emitted.
pub struct Shortcuts {
    /// `cmp; jcc` pairs, by index of the compare.
    pub cmp: Vec<bool>,
    /// `VecIndexAddr`/`SliceIndexAddr` whose address is only read by
    /// the `Load`/`Store` right after it: one indexed `mov`.
    pub idx: Vec<bool>,
    /// Temps that are a constant operand everywhere: they have
    /// neither a register nor a slot write.
    pub imm: Vec<Option<i32>>,
}

impl Shortcuts {
    pub fn none(f: &IrFn) -> Shortcuts {
        Shortcuts {
            cmp: vec![false; f.instrs.len()],
            idx: vec![false; f.instrs.len()],
            imm: vec![None; f.ntemps as usize],
        }
    }

    pub fn find(f: &IrFn) -> Shortcuts {
        let pinned = pinned_temps(f);
        let mut nuses = vec![0u32; f.ntemps as usize];
        let mut buf = Vec::new();
        for ins in &f.instrs {
            buf.clear();
            uses(ins, &mut buf);
            for t in &buf {
                if let Some(n) = nuses.get_mut(*t as usize) {
                    *n += 1;
                }
            }
        }
        let mut idx = vec![false; f.instrs.len()];
        for i in 0..f.instrs.len().saturating_sub(1) {
            if let IrInstr::VecIndexAddr { dest, .. } | IrInstr::SliceIndexAddr { dest, .. } =
                &f.instrs[i]
            {
                let next = match &f.instrs[i + 1] {
                    IrInstr::Load { addr, .. } => addr == dest,
                    IrInstr::Store { addr, src } => addr == dest && src != dest,
                    _ => false,
                };
                let t = *dest as usize;
                idx[i] = next && nuses.get(t) == Some(&1) && !pinned[t];
            }
        }
        Shortcuts {
            cmp: fused_pairs(f),
            idx,
            imm: immediates(f, &pinned),
        }
    }
}

/// Temps written once, by a `Const` that fits an imm32, and read only
/// by instructions whose emission takes a constant operand.
fn immediates(f: &IrFn, pinned: &[bool]) -> Vec<Option<i32>> {
    let n = f.ntemps as usize;
    let mut ndefs = vec![0u32; n];
    let mut ok: Vec<bool> = pinned.iter().map(|p| !p).collect();
    let mut imm = vec![None; n];
    for t in f.param_temps.iter().chain(f.ret_ptr_temp.iter()) {
        if let Some(o) = ok.get_mut(*t as usize) {
            *o = false;
        }
    }
    let mut buf = Vec::new();
    for ins in &f.instrs {
        buf.clear();
        defs(ins, &mut buf);
        for t in &buf {
            if let Some(c) = ndefs.get_mut(*t as usize) {
                *c += 1;
            }
        }
        if let IrInstr::Const { dest, val } = ins {
            if let (Some(slot), Ok(v)) = (imm.get_mut(*dest as usize), i32::try_from(*val)) {
                *slot = Some(v);
            }
        }
        // Operands that must be a register or a slot.
        buf.clear();
        match ins {
            IrInstr::Bin { op, .. } if !is_float_bin(*op) => {}
            IrInstr::Copy { .. }
            | IrInstr::Call { .. }
            | IrInstr::Return { .. } => {}
            IrInstr::Store { addr, .. } => buf.push(*addr),
            IrInstr::StoreOff { base, .. } => buf.push(*base),
            IrInstr::VecPush { vec, .. } => buf.push(*vec),
            IrInstr::VecIndexAddr { base, .. }
            | IrInstr::SliceIndexAddr { base, .. }
            | IrInstr::StrIndex { base, .. } => buf.push(*base),
            _ => uses(ins, &mut buf),
        }
        for t in &buf {
            if let Some(o) = ok.get_mut(*t as usize) {
                *o = false;
            }
        }
    }
    for t in 0..n {
        if !ok[t] || ndefs[t] != 1 {
            imm[t] = None;
        }
    }
    imm
}

/// Integer compares whose result is only ever read by a conditional
/// jump placed right after such a compare: emitted as `cmp; jcc`.
/// Loop rotation writes the same condition temp twice (loop entry
/// and loop end), so every read must be the jump of its own pair.
pub fn fused_pairs(f: &IrFn) -> Vec<bool> {
    let mut nuses = vec![0u32; f.ntemps as usize + 1];
    let mut buf = Vec::new();
    for ins in &f.instrs {
        buf.clear();
        uses(ins, &mut buf);
        for t in &buf {
            if let Some(n) = nuses.get_mut(*t as usize) {
                *n += 1;
            }
        }
    }
    let mut fused = vec![false; f.instrs.len()];
    let mut pairs = vec![0u32; f.ntemps as usize + 1];
    for i in 0..f.instrs.len().saturating_sub(1) {
        if let (
            IrInstr::Bin { dest, op, .. },
            IrInstr::JumpIf { cond, .. } | IrInstr::JumpIfNot { cond, .. },
        ) = (&f.instrs[i], &f.instrs[i + 1])
        {
            if cond == dest
                && matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                )
            {
                fused[i] = true;
                pairs[*dest as usize] += 1;
            }
        }
    }
    for i in 0..f.instrs.len() {
        if fused[i] {
            if let IrInstr::Bin { dest, .. } = &f.instrs[i] {
                fused[i] = pairs[*dest as usize] == nuses[*dest as usize];
            }
        }
    }
    fused
}

/// Emitted without any call, using only RAX/RCX/RDX/XMM as scratch.
fn is_inline(ins: &IrInstr) -> bool {
    match ins {
        IrInstr::Const { .. }
        | IrInstr::FloatConst { .. }
        | IrInstr::IntToFloat { .. }
        | IrInstr::FloatToInt { .. }
        | IrInstr::FloatToFloat { .. }
        | IrInstr::FloatToBits32 { .. }
        | IrInstr::Bits32ToFloat { .. }
        | IrInstr::StrConst { .. }
        | IrInstr::FnAddr { .. }
        | IrInstr::VTableAddr { .. }
        | IrInstr::VolatileLoad { .. }
        | IrInstr::VolatileStore { .. }
        | IrInstr::Simd { .. }
        | IrInstr::Copy { .. }
        | IrInstr::Un { .. }
        | IrInstr::Load { .. }
        | IrInstr::Store { .. }
        | IrInstr::LoadOff { .. }
        | IrInstr::StoreOff { .. }
        | IrInstr::LoadSized { .. }
        | IrInstr::StoreSized { .. }
        | IrInstr::AddrOf { .. }
        | IrInstr::IndexAddr { .. }
        | IrInstr::StrLen { .. }
        | IrInstr::VecLen { .. }
        | IrInstr::VecData { .. }
        | IrInstr::VecIndexAddr { .. }
        | IrInstr::SliceLen { .. }
        | IrInstr::SliceData { .. }
        | IrInstr::SliceIndexAddr { .. }
        | IrInstr::EnumTag { .. }
        | IrInstr::EnumPayload { .. }
        | IrInstr::StrIndex { .. }
        | IrInstr::Jump { .. }
        | IrInstr::JumpIf { .. }
        | IrInstr::JumpIfNot { .. }
        | IrInstr::Label(_)
        | IrInstr::Exit { .. }
        | IrInstr::Return { .. } => true,
        IrInstr::Bin { op, .. } => !matches!(
            op,
            IrBinOp::StrEq | IrBinOp::StrNe | IrBinOp::StrCmp
        ),
        _ => false,
    }
}

/// Emitted without touching RCX.
fn keeps_rcx(ins: &IrInstr, imm: &[Option<i32>]) -> bool {
    let imm_of = |t: &Temp| imm.get(*t as usize).copied().flatten();
    match ins {
        IrInstr::Const { .. }
        | IrInstr::FloatConst { .. }
        | IrInstr::StrConst { .. }
        | IrInstr::FnAddr { .. }
        | IrInstr::Copy { .. }
        | IrInstr::Load { .. }
        | IrInstr::Store { .. }
        | IrInstr::LoadOff { .. }
        | IrInstr::StoreOff { .. }
        | IrInstr::AddrOf { .. }
        | IrInstr::StrLen { .. }
        | IrInstr::VecLen { .. }
        | IrInstr::VecData { .. }
        | IrInstr::VecIndexAddr { .. }
        | IrInstr::SliceIndexAddr { .. }
        | IrInstr::EnumTag { .. }
        | IrInstr::EnumPayload { .. }
        | IrInstr::Jump { .. }
        | IrInstr::JumpIf { .. }
        | IrInstr::JumpIfNot { .. }
        | IrInstr::Label(_) => true,
        IrInstr::Un { op, .. } => *op != IrUnOp::NegFloat,
        IrInstr::Bin { op, rhs, .. } => match op {
            IrBinOp::Add
            | IrBinOp::Sub
            | IrBinOp::Mul
            | IrBinOp::BitAnd
            | IrBinOp::BitOr
            | IrBinOp::BitXor
            | IrBinOp::Eq
            | IrBinOp::Ne
            | IrBinOp::Lt
            | IrBinOp::Le
            | IrBinOp::Gt
            | IrBinOp::Ge => true,
            IrBinOp::Shl | IrBinOp::Shr => imm_of(rhs).is_some(),
            IrBinOp::Div | IrBinOp::Mod => {
                matches!(imm_of(rhs), Some(v) if v > 1 && v.count_ones() == 1)
            }
            _ => false,
        },
        _ => false,
    }
}

fn is_float_bin(op: IrBinOp) -> bool {
    matches!(
        op,
        IrBinOp::FAdd
            | IrBinOp::FSub
            | IrBinOp::FMul
            | IrBinOp::FDiv
            | IrBinOp::FEq
            | IrBinOp::FNe
            | IrBinOp::FLt
            | IrBinOp::FLe
            | IrBinOp::FGt
            | IrBinOp::FGe
    )
}

/// The result is written after every operand has been read, so it may
/// share a register with an operand that ends here.
fn writes_last(ins: &IrInstr) -> bool {
    match ins {
        IrInstr::Copy { .. }
        | IrInstr::Load { .. }
        | IrInstr::LoadOff { .. }
        | IrInstr::VecLen { .. }
        | IrInstr::VecData { .. }
        | IrInstr::VecIndexAddr { .. }
        | IrInstr::SliceIndexAddr { .. }
        | IrInstr::StrIndex { .. }
        | IrInstr::Un { .. }
        | IrInstr::Call { .. } => true,
        IrInstr::Bin { .. } => is_inline(ins),
        _ => false,
    }
}

/// Temps some instruction reaches through memory (see the module doc).
pub fn pinned_temps(f: &IrFn) -> Vec<bool> {
    let n = f.ntemps as usize;
    let mut pinned = vec![false; n];
    let mut pin = |pinned: &mut Vec<bool>, t: Temp| {
        if let Some(p) = pinned.get_mut(t as usize) {
            *p = true;
        }
    };
    for (b, len) in &f.multi {
        for t in *b..*b + *len {
            pin(&mut pinned, t);
        }
    }
    let mut buf = Vec::new();
    for ins in &f.instrs {
        match ins {
            IrInstr::Asm { .. } => return vec![true; n],
            IrInstr::AddrOf { src, .. } => pin(&mut pinned, *src),
            IrInstr::IndexAddr { base, .. } => pin(&mut pinned, *base),
            IrInstr::Simd { .. }
            | IrInstr::IntToFloat { .. }
            | IrInstr::FloatToInt { .. }
            | IrInstr::FloatToFloat { .. }
            | IrInstr::FloatToBits32 { .. }
            | IrInstr::Bits32ToFloat { .. }
            | IrInstr::Un {
                op: IrUnOp::NegFloat,
                ..
            } => {
                buf.clear();
                defs(ins, &mut buf);
                uses(ins, &mut buf);
                for t in &buf {
                    pin(&mut pinned, *t);
                }
            }
            IrInstr::Bin { op, .. } if is_float_bin(*op) => {
                buf.clear();
                defs(ins, &mut buf);
                uses(ins, &mut buf);
                for t in &buf {
                    pin(&mut pinned, *t);
                }
            }
            _ => {}
        }
    }
    pinned
}

/// What each call may destroy: `Some(set)` for a Ferra function,
/// `None` for anything that may change every register.
pub type Clobbers<'a> = dyn Fn(&str) -> Option<RegSet> + 'a;

/// Volatile registers a function changes when it has no plan of its
/// own: argument registers of its calls, and what the callees change.
fn call_clobbers(f: &IrFn, clobbers: &Clobbers) -> RegSet {
    let mut set: RegSet = 0;
    for ins in &f.instrs {
        match ins {
            IrInstr::Call { name, args, .. } => {
                set |= clobbers(name).unwrap_or(ALL_REGS);
                for r in ARGS.iter().take(args.len()) {
                    set |= 1 << r;
                }
            }
            IrInstr::Asm { .. } => return ALL_REGS,
            _ if is_inline(ins) => {}
            _ => return ALL_REGS,
        }
    }
    set
}

/// Live ranges `[start, end]` a register is taken for, by start.
#[derive(Default)]
struct Busy(std::collections::BTreeMap<usize, usize>);

impl Busy {
    fn fits(&self, segs: &[(usize, usize)]) -> bool {
        segs.iter().all(|&(s, e)| {
            self.0
                .range(..=e)
                .next_back()
                .is_none_or(|(_, &other_end)| other_end < s)
        })
    }
    fn take(&mut self, segs: &[(usize, usize)]) {
        self.0.extend(segs.iter().copied());
    }
}

/// A register-to-register move the emitter drops when both sides end
/// up in the same register.
#[derive(Clone, Copy)]
enum Hint {
    Reg(u8, i64),
    Same(u32, i64),
}

/// Weight of an access: this factor per loop level around it.
const LOOP: i64 = 5;
/// A write weighs more than a read: a value stored and read back
/// right away waits for the store, a value only read back does not.
const DEF: i64 = 3;

/// Build the allocation for `f`. Without candidates (or for inline
/// asm and huge functions) every temp stays in its slot; a function
/// with asm saves all of `REGS` instead (`emit_fn`).
pub fn plan(f: &IrFn, sc: &Shortcuts, clobbers: &Clobbers) -> Plan {
    let n = f.ntemps as usize;
    let ni = f.instrs.len();
    let mut plan = Plan {
        clobbered: call_clobbers(f, clobbers),
        ..Plan::default()
    };
    if n == 0 || ni == 0 || f.instrs.iter().any(|i| matches!(i, IrInstr::Asm { .. })) {
        return plan;
    }
    let pinned = pinned_temps(f);

    // Labels, basic blocks.
    let mut label_pos: HashMap<LabelId, usize> = HashMap::new();
    for (i, ins) in f.instrs.iter().enumerate() {
        if let IrInstr::Label(l) = ins {
            label_pos.insert(*l, i);
        }
    }
    let mut block_of = vec![0usize; ni];
    let mut block_start: Vec<usize> = vec![0];
    for i in 0..ni {
        let new_block = i > 0
            && (matches!(f.instrs[i], IrInstr::Label(_))
                || matches!(
                    f.instrs[i - 1],
                    IrInstr::Jump { .. }
                        | IrInstr::JumpIf { .. }
                        | IrInstr::JumpIfNot { .. }
                        | IrInstr::Return { .. }
                        | IrInstr::Exit { .. }
                ));
        if new_block {
            block_start.push(i);
        }
        block_of[i] = block_start.len() - 1;
    }
    let nb = block_start.len();
    let block_end = |b: usize| -> usize {
        if b + 1 < nb {
            block_start[b + 1] - 1
        } else {
            ni - 1
        }
    };

    // Loop depth from back-edges (jump to an earlier label).
    let mut diff = vec![0i32; ni + 1];
    for (j, ins) in f.instrs.iter().enumerate() {
        let target = match ins {
            IrInstr::Jump { label }
            | IrInstr::JumpIf { label, .. }
            | IrInstr::JumpIfNot { label, .. } => label_pos.get(label),
            _ => None,
        };
        if let Some(&l) = target {
            if l < j {
                diff[l] += 1;
                diff[j + 1] -= 1;
            }
        }
    }
    let mut depth = vec![0u32; ni];
    let mut cur = 0i32;
    for i in 0..ni {
        cur += diff[i];
        depth[i] = cur.clamp(0, 4) as u32;
    }
    // Code a forward jump of the same loop skips runs half as often.
    let mut skip = vec![0i32; ni + 1];
    for (j, ins) in f.instrs.iter().enumerate() {
        if let IrInstr::JumpIf { label, .. } | IrInstr::JumpIfNot { label, .. } = ins {
            match label_pos.get(label) {
                Some(&l) if l > j && depth[l] == depth[j] => {
                    skip[j + 1] += 1;
                    skip[l] -= 1;
                }
                _ => {}
            }
        }
    }
    let mut cur = 0;
    let skips: Vec<i32> = skip
        .iter()
        .map(|d| {
            cur += d;
            cur.clamp(0, 4)
        })
        .collect();
    let wt = |i: usize| -> i64 { (LOOP.pow(depth[i]) * 16) >> skips[i] };

    // Per-instruction effective defs/uses (fused compare: reads
    // lhs/rhs, defines nothing; the jump then reads nothing; same
    // for the address of a fused index pair; constant operands are
    // not accesses).
    let eff = |i: usize, d: &mut Vec<Temp>, u: &mut Vec<Temp>| {
        d.clear();
        u.clear();
        let ins = &f.instrs[i];
        if i > 0 && sc.cmp[i - 1] {
            // the jump of a fused pair
        } else if i > 0 && sc.idx[i - 1] {
            match ins {
                IrInstr::Load { dest, .. } => d.push(*dest),
                IrInstr::Store { src, .. } => u.push(*src),
                _ => {}
            }
        } else {
            if !sc.cmp[i] && !sc.idx[i] {
                defs(ins, d);
            }
            uses(ins, u);
        }
        let access = |t: &Temp| !matches!(sc.imm.get(*t as usize), Some(Some(_)));
        d.retain(access);
        u.retain(access);
    };

    // Access counts and weights; a parameter is written on entry.
    let mut cnt = vec![0u32; n];
    let mut ndefs = vec![0u32; n];
    let mut weight = vec![0i64; n];
    let (mut d, mut u) = (Vec::new(), Vec::new());
    let params: Vec<Temp> = f
        .param_temps
        .iter()
        .chain(f.ret_ptr_temp.iter())
        .copied()
        .collect();
    for i in 0..ni {
        eff(i, &mut d, &mut u);
        for (list, k) in [(&d, DEF), (&u, 1)] {
            for t in list {
                cnt[*t as usize] += 1;
                weight[*t as usize] += k * wt(i);
            }
        }
        for t in &d {
            ndefs[*t as usize] += 1;
        }
    }
    for t in &params {
        if cnt[*t as usize] == 0 && !pinned[*t as usize] {
            plan.dead_params.push(*t);
        } else {
            cnt[*t as usize] += 1;
            ndefs[*t as usize] += 1;
            weight[*t as usize] += 16;
        }
    }
    // Candidates: unpinned, accessed at least twice.
    let mut cid = vec![u32::MAX; n];
    let mut cands: Vec<Temp> = Vec::new();
    for t in 0..n {
        if !pinned[t] && cnt[t] >= 2 {
            cid[t] = cands.len() as u32;
            cands.push(t as Temp);
        }
    }
    let nc = cands.len();
    let words = nc.div_ceil(64);
    if nc == 0 || nb.saturating_mul(words) > 1_000_000 {
        return plan;
    }
    // `eff` in terms of candidates.
    let ceff = |i: usize, d: &mut Vec<u32>, u: &mut Vec<u32>| {
        eff(i, d, u);
        for v in [d, u] {
            for t in v.iter_mut() {
                *t = cid[*t as usize];
            }
            v.retain(|c| *c != u32::MAX);
        }
    };

    // Per-block use/def over candidates.
    let mut ub = vec![0u64; nb * words];
    let mut db = vec![0u64; nb * words];
    for i in 0..ni {
        let b = block_of[i];
        ceff(i, &mut d, &mut u);
        for c in &u {
            let (w, bit) = (*c as usize / 64, 1u64 << (c % 64));
            if db[b * words + w] & bit == 0 {
                ub[b * words + w] |= bit;
            }
        }
        for c in &d {
            db[b * words + *c as usize / 64] |= 1u64 << (c % 64);
        }
    }
    // Successors.
    let mut succ: Vec<[usize; 2]> = vec![[usize::MAX; 2]; nb];
    for b in 0..nb {
        let last = block_end(b);
        let next = if b + 1 < nb { b + 1 } else { usize::MAX };
        match &f.instrs[last] {
            IrInstr::Jump { label } => {
                succ[b][0] = label_pos.get(label).map_or(usize::MAX, |&p| block_of[p]);
            }
            IrInstr::JumpIf { label, .. } | IrInstr::JumpIfNot { label, .. } => {
                succ[b][0] = label_pos.get(label).map_or(usize::MAX, |&p| block_of[p]);
                succ[b][1] = next;
            }
            IrInstr::Return { .. } | IrInstr::Exit { .. } => {}
            _ => succ[b][0] = next,
        }
    }
    let mut live_in = vec![0u64; nb * words];
    let mut live_out = vec![0u64; nb * words];
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            for w in 0..words {
                let mut out = 0u64;
                for s in succ[b] {
                    if s != usize::MAX {
                        out |= live_in[s * words + w];
                    }
                }
                let inn = ub[b * words + w] | (out & !db[b * words + w]);
                if out != live_out[b * words + w] || inn != live_in[b * words + w] {
                    live_out[b * words + w] = out;
                    live_in[b * words + w] = inn;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Live ranges. Instruction i reads at 2i+2 and writes at 2i+3
    // (at 2i+2 unless `writes_last`); parameters arrive at 0.
    // `kill[i]`: registers lost at i, `through[i]`: candidates live
    // across an instruction that loses some.
    let kill: Vec<Option<RegSet>> = f
        .instrs
        .iter()
        .map(|ins| match ins {
            IrInstr::Call { name, args, .. } => Some(clobbers(name).map_or(ALL_REGS, |m| {
                ARGS.iter().take(args.len()).fold(m, |m, r| m | 1 << r)
            })),
            _ if is_inline(ins) => None,
            _ => Some(ALL_REGS),
        })
        .collect();
    let is_call = |i: usize| matches!(f.instrs[i], IrInstr::Call { .. });
    let bits = |set: &[u64], b: usize| -> Vec<u32> {
        let mut out = Vec::new();
        for w in 0..words {
            let mut x = set[b * words + w];
            while x != 0 {
                out.push((w * 64) as u32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
        out
    };
    let mut segs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
    let mut through: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut open = vec![usize::MAX; nc]; // end of the range being built
    let mut live: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let add = |segs: &mut Vec<Vec<(usize, usize)>>, c: usize, s: usize, e: usize| {
        // Built backwards: joins the range that starts right after.
        if let Some(last) = segs[c].last_mut() {
            if e + 1 >= last.0 {
                last.0 = last.0.min(s);
                return;
            }
        }
        segs[c].push((s, e));
    };
    for b in (0..nb).rev() {
        let (bs, be) = (block_start[b], block_end(b));
        live.clear();
        for c in bits(&live_out, b) {
            open[c as usize] = 2 * be + 3;
            live.insert(c);
        }
        for i in (bs..=be).rev() {
            ceff(i, &mut d, &mut u);
            let fused_load = i > 0 && sc.idx[i - 1];
            let at = if fused_load || writes_last(&f.instrs[i]) {
                2 * i + 3
            } else {
                2 * i + 2
            };
            for c in &d {
                let c = *c as usize;
                let end = if live.remove(&(c as u32)) { open[c] } else { 2 * i + 3 };
                add(&mut segs, c, at, end);
            }
            if kill[i].is_some() {
                through.insert(i, live.iter().copied().collect());
            }
            for c in &u {
                if live.insert(*c) {
                    open[*c as usize] = 2 * i + 2;
                }
            }
        }
        for c in &live {
            add(&mut segs, *c as usize, 2 * bs + 2, open[*c as usize]);
        }
    }
    // Live on entry without being a parameter (a path that reads it
    // before writing): left in its slot.
    let mut reject = vec![false; nc];
    for c in bits(&live_in, 0) {
        reject[c as usize] = true;
    }
    for t in &params {
        let c = cid[*t as usize];
        if c != u32::MAX {
            reject[c as usize] = false;
            let end = if live_in[c as usize / 64] & 1u64 << (c % 64) != 0 { 1 } else { 0 };
            add(&mut segs, c as usize, 0, end);
        }
    }
    for s in &mut segs {
        s.reverse();
    }

    // Cost of losing the register, per candidate: in every register
    // (helpers) and per volatile one (calls). A store is saved when
    // the value is written once: it goes to the slot there and then.
    let mut lost = vec![(0i64, 0i64); nc]; // helpers: (stores, reloads)
    let mut lost_v = vec![[0i64; VOLATILE.len()]; nc]; // calls, per register
    let mut hints: Vec<Vec<Hint>> = vec![Vec::new(); nc];
    let mut def_w = vec![0i64; nc];
    for (k, t) in params.iter().enumerate() {
        let c = cid[*t as usize];
        if c != u32::MAX {
            def_w[c as usize] += 16;
            if let Some(r) = ARGS.get(k) {
                hints[c as usize].push(Hint::Reg(*r, 16));
            }
        }
    }
    for i in 0..ni {
        ceff(i, &mut d, &mut u);
        let w = wt(i);
        for c in &d {
            def_w[*c as usize] += w;
        }
        if let Some(k) = kill[i] {
            for c in &through[&i] {
                let c = *c as usize;
                if is_call(i) && k != ALL_REGS {
                    for (j, r) in VOLATILE.iter().enumerate() {
                        if k & 1 << r != 0 {
                            lost_v[c][j] += w;
                        }
                    }
                } else {
                    lost[c].0 += w;
                    lost[c].1 += w;
                }
            }
            if !is_call(i) {
                // Read and written in the slot.
                for c in &u {
                    lost[*c as usize].0 += w;
                    if !through[&i].contains(c) {
                        lost[*c as usize].1 += w;
                    }
                }
                for c in &d {
                    lost[*c as usize].1 += 2 * w;
                }
            }
        }
        let pair = |a: Temp, b: Temp, w: i64, hints: &mut Vec<Vec<Hint>>| {
            let (ca, cb) = (cid[a as usize], cid[b as usize]);
            if ca != u32::MAX && cb != u32::MAX && ca != cb {
                hints[ca as usize].push(Hint::Same(cb, w));
                hints[cb as usize].push(Hint::Same(ca, w));
            }
        };
        match &f.instrs[i] {
            IrInstr::Copy { dest, src } => pair(*dest, *src, w, &mut hints),
            IrInstr::Bin { dest, lhs, .. } if !sc.cmp[i] && is_inline(&f.instrs[i]) => {
                pair(*dest, *lhs, w / 2, &mut hints)
            }
            IrInstr::Call { args, .. } => {
                for (k, a) in args.iter().take(6).enumerate() {
                    let c = cid[*a as usize];
                    if c != u32::MAX {
                        hints[c as usize].push(Hint::Reg(ARGS[k], w));
                    }
                }
            }
            _ => {}
        }
    }
    let homed = |c: usize, stores: i64| ndefs[cands[c] as usize] == 1 && def_w[c] < stores;
    // Net gain of candidate c in register r.
    let gain = |c: usize, r: u8| -> i64 {
        let calls = VOLATILE
            .iter()
            .position(|v| *v == r)
            .map_or(0, |j| lost_v[c][j]);
        let stores = lost[c].0 + calls;
        let stores = if homed(c, stores) { def_w[c] } else { stores };
        weight[cands[c] as usize] - stores - lost[c].1 - calls
    };

    // Parameters arrive in RCX, and some instructions change it.
    let mut rcx_lost = vec![(0, 1)];
    for (i, ins) in f.instrs.iter().enumerate() {
        if !keeps_rcx(ins, &sc.imm) {
            rcx_lost.push((2 * i + 2, 2 * i + 3));
        }
    }

    // Give out registers in priority order; try two orders (whole
    // gain, gain per length) and keep the better result.
    let best_gain: Vec<i64> = (0..nc)
        .map(|c| REGS.iter().chain(&VOLATILE).map(|r| gain(c, *r)).max().unwrap_or(0))
        .collect();
    let len: Vec<i64> = segs
        .iter()
        .map(|s| s.iter().map(|(a, b)| (b - a + 1) as i64).sum::<i64>().max(1))
        .collect();
    let mut order: Vec<usize> = (0..nc)
        .filter(|c| !reject[*c] && best_gain[*c] > 0 && !segs[*c].is_empty())
        .collect();
    let mut best: Option<(i64, Vec<u8>)> = None;
    for by_density in [false, true] {
        order.sort_by_key(|&c| {
            let key = if by_density {
                best_gain[c].saturating_mul(4096) / len[c]
            } else {
                best_gain[c]
            };
            (std::cmp::Reverse(key), c)
        });
        let mut busy: [Busy; 16] = Default::default();
        busy[RCX as usize].take(&rcx_lost);
        let mut assigned = vec![NONE; nc];
        let mut reg_gain = [0i64; 16];
        for &c in &order {
            let mut pick: Option<(i64, u8)> = None;
            for r in VOLATILE.iter().chain(&REGS).copied() {
                let g = gain(c, r);
                // A new callee-saved register costs its save/restore.
                let first = REGS.contains(&r) && busy[r as usize].0.is_empty();
                if g - if first { 32 } else { 0 } <= 0 {
                    continue;
                }
                let bonus: i64 = hints[c]
                    .iter()
                    .map(|h| match h {
                        Hint::Reg(hr, w) if *hr == r => *w,
                        Hint::Same(o, w) if assigned[*o as usize] == r => *w,
                        _ => 0,
                    })
                    .sum();
                let score = 4 * (g + bonus) - if first { 128 } else { 0 };
                if pick.is_none_or(|(s, _)| score > s) && busy[r as usize].fits(&segs[c]) {
                    pick = Some((score, r));
                }
            }
            if let Some((_, r)) = pick {
                assigned[c] = r;
                busy[r as usize].take(&segs[c]);
                reg_gain[r as usize] += gain(c, r);
            }
        }
        for a in assigned.iter_mut() {
            if *a != NONE && REGS.contains(a) && reg_gain[*a as usize] <= 32 {
                *a = NONE;
            }
        }
        let used = REGS.iter().filter(|r| assigned.contains(r)).count() as i64;
        let total: i64 = (0..nc)
            .filter(|c| assigned[*c] != NONE)
            .map(|c| {
                let r = assigned[c];
                let moves: i64 = hints[c]
                    .iter()
                    .map(|h| match h {
                        Hint::Reg(hr, w) if *hr == r => *w,
                        Hint::Same(o, w) if (*o as usize) < c && assigned[*o as usize] == r => *w,
                        _ => 0,
                    })
                    .sum();
                gain(c, r) + moves
            })
            .sum::<i64>()
            - 32 * used;
        if best.as_ref().is_none_or(|(t, _)| total > *t) {
            best = Some((total, assigned));
        }
    }
    let Some((_, assigned)) = best else {
        return plan;
    };

    plan.ra = vec![NONE; n];
    plan.home = vec![false; n];
    for c in 0..nc {
        let r = assigned[c];
        if r == NONE {
            continue;
        }
        let t = cands[c] as usize;
        plan.ra[t] = r;
        let calls = VOLATILE.iter().position(|v| *v == r).map_or(0, |j| lost_v[c][j]);
        plan.home[t] = homed(c, lost[c].0 + calls);
        if REGS.contains(&r) {
            if !plan.used.contains(&r) {
                plan.used.push(r);
            }
        } else {
            plan.clobbered |= 1 << r;
        }
    }

    // Stores and reloads around the instructions that lose registers.
    // Backwards per block: a reload is needed when the register is
    // read before it is lost again (or the block ends with it live).
    // Forwards: a store only when the slot is out of date.
    let mut in_reg = vec![false; nc]; // backwards: register value wanted
    let mut fresh = vec![false; nc]; // forwards: slot holds the value
    for b in 0..nb {
        let (bs, be) = (block_start[b], block_end(b));
        if !(bs..=be).any(|i| kill[i].is_some()) {
            continue;
        }
        in_reg.fill(false);
        for c in bits(&live_out, b) {
            in_reg[c as usize] = true;
        }
        for i in (bs..=be).rev() {
            ceff(i, &mut d, &mut u);
            let Some(k) = kill[i] else {
                for c in &d {
                    in_reg[*c as usize] = false;
                }
                for c in &u {
                    in_reg[*c as usize] = true;
                }
                continue;
            };
            let lost_here = |c: u32| {
                let r = assigned[c as usize];
                r != NONE && k & 1 << r != 0
            };
            let mut after = Vec::new();
            for c in &through[&i] {
                if lost_here(*c) {
                    if in_reg[*c as usize] {
                        after.push((cands[*c as usize], assigned[*c as usize]));
                    }
                    in_reg[*c as usize] = false;
                }
            }
            for c in &d {
                if !is_call(i) && lost_here(*c) && in_reg[*c as usize] {
                    after.push((cands[*c as usize], assigned[*c as usize]));
                }
                in_reg[*c as usize] = false;
            }
            if is_call(i) {
                for c in &u {
                    in_reg[*c as usize] = true;
                }
            }
            if !after.is_empty() {
                plan.after.insert(i, after);
            }
        }
        for c in 0..nc {
            fresh[c] = plan.home[cands[c] as usize];
        }
        for i in bs..=be {
            ceff(i, &mut d, &mut u);
            if let Some(k) = kill[i] {
                let mut before = Vec::new();
                let reads = if is_call(i) { &[][..] } else { &u[..] };
                for c in through[&i].iter().chain(reads) {
                    let (t, r) = (cands[*c as usize], assigned[*c as usize]);
                    if r != NONE && k & 1 << r != 0 && !fresh[*c as usize] {
                        fresh[*c as usize] = true;
                        before.push((t, r));
                    }
                }
                if !before.is_empty() {
                    plan.before.insert(i, before);
                }
            }
            for c in &d {
                fresh[*c as usize] =
                    plan.home[cands[*c as usize] as usize] || (kill[i].is_some() && !is_call(i));
            }
        }
    }
    plan
}

/// Does the emitter have to hide the registers from this instruction
/// (it reads and writes the home slots, see `Plan::before`)?
pub fn in_slots(ins: &IrInstr) -> bool {
    !is_inline(ins) && !matches!(ins, IrInstr::Call { .. })
}
