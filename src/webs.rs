//! Splits a temp that is used for unrelated values (the same `i` in
//! two loops) into one temp per value, so that each gets its own
//! register (docs/design/REGALLOC-V2.md, section "Optimiser").
//!
//! A *web* is a set of writes that reach a common read. Union-find
//! over the writes and over one node per (block, temp live on entry).
//! Temps reached through memory keep their name: see `fixed`.

use crate::gvn::blocks_of;
use crate::ir::{IrFn, IrInstr, Temp};
use crate::opt::{defs, map_def, map_uses, uses};

/// Functions where blocks x temps would cost too much memory.
const MAX_WORDS: usize = 1_000_000;

fn find(up: &mut [u32], mut x: u32) -> u32 {
    while up[x as usize] != x {
        up[x as usize] = up[up[x as usize] as usize];
        x = up[x as usize];
    }
    x
}

/// Temps that cannot be renamed: addressed through memory, or in an
/// operand `map_uses`/`map_def` leaves alone.
pub fn fixed(f: &IrFn) -> Vec<bool> {
    let mut fixed = crate::regalloc::pinned_temps(f);
    let far = f.ntemps;
    let (mut plain, mut moved) = (Vec::new(), Vec::new());
    for ins in &f.instrs {
        let mut copy = ins.clone();
        map_uses(&mut copy, &|t| t + far);
        map_def(&mut copy, &|t| t + far);
        for list in [uses, defs] {
            plain.clear();
            moved.clear();
            list(ins, &mut plain);
            list(&copy, &mut moved);
            for (a, b) in plain.iter().zip(&moved) {
                if *b != *a + far {
                    fixed[*a as usize] = true;
                }
            }
        }
    }
    fixed
}

pub fn split(f: &mut IrFn) {
    let n = f.ntemps as usize;
    let mut buf = Vec::new();
    let mut writes = vec![0u32; n];
    for t in f.param_temps.iter().chain(f.ret_ptr_temp.iter()) {
        writes[*t as usize] += 1;
    }
    for ins in &f.instrs {
        buf.clear();
        defs(ins, &mut buf);
        for t in &buf {
            writes[*t as usize] += 1;
        }
    }
    if !writes.iter().any(|w| *w > 1) {
        return;
    }
    let fixed = fixed(f);
    let mut id = vec![u32::MAX; n];
    let mut temps: Vec<Temp> = Vec::new();
    for t in 0..n {
        if writes[t] > 1 && !fixed[t] {
            id[t] = temps.len() as u32;
            temps.push(t as Temp);
        }
    }
    let nc = temps.len();
    let blocks = blocks_of(&f.instrs);
    let (nb, words) = (blocks.len(), nc.div_ceil(64));
    if nc == 0 || nb.saturating_mul(words) > MAX_WORDS {
        return;
    }

    // Liveness of the candidates.
    let mut read = vec![0u64; nb * words];
    let mut written = vec![0u64; nb * words];
    for (b, bl) in blocks.iter().enumerate() {
        for ins in &f.instrs[bl.start..bl.end] {
            buf.clear();
            uses(ins, &mut buf);
            for t in &buf {
                let c = id[*t as usize] as usize;
                if c < nc && written[b * words + c / 64] & 1 << (c % 64) == 0 {
                    read[b * words + c / 64] |= 1 << (c % 64);
                }
            }
            buf.clear();
            defs(ins, &mut buf);
            for t in &buf {
                let c = id[*t as usize] as usize;
                if c < nc {
                    written[b * words + c / 64] |= 1 << (c % 64);
                }
            }
        }
    }
    let mut live = read;
    loop {
        let mut changed = false;
        for b in (0..nb).rev() {
            for w in 0..words {
                let out = blocks[b]
                    .succs
                    .iter()
                    .fold(0u64, |o, s| o | live[s * words + w]);
                let v = live[b * words + w] | (out & !written[b * words + w]);
                changed |= v != live[b * words + w];
                live[b * words + w] = v;
            }
        }
        if !changed {
            break;
        }
    }
    let live_in = |b: usize| {
        let live = &live;
        (0..nc).filter(move |c| live[b * words + c / 64] & 1 << (c % 64) != 0)
    };

    // Nodes: 0..nc = the value on function entry, then the entries of
    // each block, then the writes.
    let mut up: Vec<u32> = (0..nc as u32).collect();
    let mut entry: Vec<Vec<(usize, u32)>> = Vec::with_capacity(nb);
    for b in 0..nb {
        entry.push(
            live_in(b)
                .map(|c| {
                    let node = up.len() as u32;
                    up.push(node);
                    (c, node)
                })
                .collect(),
        );
    }
    for (c, node) in &entry[0] {
        up[*node as usize] = *c as u32;
    }
    // Node each instruction reads / writes per candidate operand.
    let mut now = vec![u32::MAX; nc];
    let mut reads: Vec<Vec<(Temp, u32)>> = vec![Vec::new(); f.instrs.len()];
    let mut makes: Vec<Vec<(Temp, u32)>> = vec![Vec::new(); f.instrs.len()];
    for (b, bl) in blocks.iter().enumerate() {
        now.fill(u32::MAX);
        if b == 0 {
            for (c, v) in now.iter_mut().enumerate() {
                *v = c as u32;
            }
        }
        for (c, node) in &entry[b] {
            now[*c] = *node;
        }
        for i in bl.start..bl.end {
            buf.clear();
            uses(&f.instrs[i], &mut buf);
            for t in &buf {
                let c = id[*t as usize] as usize;
                if c < nc {
                    reads[i].push((*t, now[c]));
                }
            }
            buf.clear();
            defs(&f.instrs[i], &mut buf);
            for t in &buf {
                let c = id[*t as usize] as usize;
                if c < nc {
                    let node = up.len() as u32;
                    up.push(node);
                    now[c] = node;
                    makes[i].push((*t, node));
                }
            }
        }
        for s in &bl.succs {
            for (c, node) in &entry[*s] {
                if now[*c] != u32::MAX {
                    let (x, y) = (find(&mut up, now[*c]), find(&mut up, *node));
                    up[x.max(y) as usize] = x.min(y);
                }
            }
        }
    }

    // The web of the entry value (else the first one met) keeps the name.
    let mut name = vec![u32::MAX; up.len()];
    let mut taken = vec![false; nc];
    let mut is_param = vec![false; n];
    for t in f.param_temps.iter().chain(f.ret_ptr_temp.iter()) {
        is_param[*t as usize] = true;
    }
    for c in 0..nc {
        if is_param[temps[c] as usize] || entry[0].iter().any(|(e, _)| *e == c) {
            let root = find(&mut up, c as u32);
            name[root as usize] = temps[c];
            taken[c] = true;
        }
    }
    let mut ntemps = f.ntemps;
    for i in 0..f.instrs.len() {
        for list in [&mut reads[i], &mut makes[i]] {
            for (t, node) in list.iter_mut() {
                if *node == u32::MAX {
                    *node = *t; // unreachable code
                    continue;
                }
                let root = find(&mut up, *node) as usize;
                if name[root] == u32::MAX {
                    let c = id[*t as usize] as usize;
                    name[root] = if taken[c] {
                        ntemps += 1;
                        ntemps - 1
                    } else {
                        taken[c] = true;
                        *t
                    };
                }
                *node = name[root];
            }
        }
        let to = |list: &[(Temp, u32)], t: Temp| {
            list.iter().find(|(x, _)| *x == t).map_or(t, |(_, new)| *new)
        };
        if reads[i].iter().chain(&makes[i]).any(|(a, b)| a != b) {
            let ins: &mut IrInstr = &mut f.instrs[i];
            map_uses(ins, &|t| to(&reads[i], t));
            map_def(ins, &|t| to(&makes[i], t));
        }
    }
    f.ntemps = ntemps;
}
