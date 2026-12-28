use std::collections::{HashMap, HashSet};

use crate::ir::{BlockId, IrFunc};

#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub body: HashSet<BlockId>,
    pub latches: Vec<BlockId>,
    pub exits: Vec<BlockId>,
}

#[derive(Debug, Clone)]
pub struct IrreducibleScc {
    pub nodes: HashSet<BlockId>,
    pub entries: Vec<BlockId>,
    pub exits: Vec<BlockId>,
}

#[derive(Debug, Clone)]
pub struct CfgAnalysis {
    pub n: usize,
    pub entry: BlockId,
    pub preds: Vec<Vec<BlockId>>,
    pub succs: Vec<Vec<BlockId>>,
    pub reachable: Vec<bool>,
    pub rpo: Vec<BlockId>,
    pub rpo_index: Vec<usize>,
    pub idom: Vec<Option<BlockId>>,
    pub ipdom: Vec<Option<BlockId>>,
    pub loops: HashMap<BlockId, NaturalLoop>,
    pub irreducible_sccs: Vec<IrreducibleScc>,
    pub node_to_irred: HashMap<BlockId, usize>,
}

impl CfgAnalysis {
    pub fn compute(func: &IrFunc) -> Self {
        let n = func.blocks.len();
        let entry = func.entry;
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];

        for bb in &func.blocks {
            let mut s = bb.term.successors();
            s.retain(|&t| t < n);
            for &t in &s {
                if !preds[t].contains(&bb.id) {
                    preds[t].push(bb.id);
                }
            }
            succs[bb.id] = s;
        }

        // 1. Iterative DFS for reachable set and Reverse Post-Order (RPO)
        let mut reachable = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        if entry < n {
            let mut stack: Vec<(BlockId, usize)> = vec![(entry, 0)];
            reachable[entry] = true;
            while let Some((u, idx)) = stack.last_mut() {
                let u_id = *u;
                if *idx < succs[u_id].len() {
                    let v = succs[u_id][*idx];
                    *idx += 1;
                    if !reachable[v] {
                        reachable[v] = true;
                        stack.push((v, 0));
                    }
                } else {
                    postorder.push(u_id);
                    stack.pop();
                }
            }
        }
        let mut rpo = postorder;
        rpo.reverse();
        let mut rpo_index = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b] = i;
        }

        // 2. Cooper-Harvey-Kennedy iterative Dominators
        let idom = compute_idom(n, entry, &preds, &rpo, &rpo_index, &reachable);

        // 3. Post-Dominators on reversed CFG with virtual exit node `n`
        let ipdom = compute_ipdom(n, &succs, &reachable);

        // 4. Natural Loops (dominator back-edges u -> h where h dominates u)
        let mut loops: HashMap<BlockId, NaturalLoop> = HashMap::new();
        for &u in &rpo {
            for &h in &succs[u] {
                if dominates_arr(&idom, h, u) {
                    let entry_loop = loops.entry(h).or_insert_with(|| NaturalLoop {
                        header: h,
                        body: HashSet::new(),
                        latches: Vec::new(),
                        exits: Vec::new(),
                    });
                    if !entry_loop.latches.contains(&u) {
                        entry_loop.latches.push(u);
                    }
                    entry_loop.body.insert(h);
                    if entry_loop.body.insert(u) {
                        let mut work = vec![u];
                        while let Some(w) = work.pop() {
                            for &p in &preds[w] {
                                if reachable[p] && entry_loop.body.insert(p) {
                                    work.push(p);
                                }
                            }
                        }
                    }
                }
            }
        }
        // Compute exit blocks for each natural loop
        for lp in loops.values_mut() {
            let mut exits = Vec::new();
            for &b in &lp.body {
                for &s in &succs[b] {
                    if !lp.body.contains(&s) && !exits.contains(&s) {
                        exits.push(s);
                    }
                }
            }
            exits.sort_unstable();
            lp.exits = exits;
        }

        // 5. Tarjan SCC decomposition to identify genuinely irreducible multi-entry SCCs
        let sccs = tarjan_scc(n, &succs, &reachable);
        let mut irreducible_sccs = Vec::new();
        let mut node_to_irred = HashMap::new();
        for comp in sccs {
            if comp.len() <= 1 {
                continue;
            }
            let set: HashSet<BlockId> = comp.iter().copied().collect();
            let mut entries = Vec::new();
            for &b in &comp {
                if b == entry || preds[b].iter().any(|p| reachable[*p] && !set.contains(p)) {
                    entries.push(b);
                }
            }
            if entries.len() >= 2 {
                let mut exits = Vec::new();
                for &b in &comp {
                    for &s in &succs[b] {
                        if !set.contains(&s) && !exits.contains(&s) {
                            exits.push(s);
                        }
                    }
                }
                entries.sort_unstable();
                exits.sort_unstable();
                let scc_idx = irreducible_sccs.len();
                for &b in &comp {
                    node_to_irred.insert(b, scc_idx);
                }
                irreducible_sccs.push(IrreducibleScc {
                    nodes: set,
                    entries,
                    exits,
                });
            }
        }

        Self {
            n,
            entry,
            preds,
            succs,
            reachable,
            rpo,
            rpo_index,
            idom,
            ipdom,
            loops,
            irreducible_sccs,
            node_to_irred,
        }
    }

    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        dominates_arr(&self.idom, a, b)
    }

    /// Return the innermost natural loop containing `b` (if any), by smallest body size.
    pub fn innermost_loop_of(&self, b: BlockId) -> Option<&NaturalLoop> {
        self.loops
            .values()
            .filter(|lp| lp.body.contains(&b))
            .min_by_key(|lp| lp.body.len())
    }
}

fn dominates_arr(idom: &[Option<BlockId>], a: BlockId, mut b: BlockId) -> bool {
    if a == b {
        return true;
    }
    let mut steps = 0usize;
    let limit = idom.len();
    while steps <= limit {
        match idom.get(b).copied().flatten() {
            Some(p) if p == a => return true,
            Some(p) if p == b => return false,
            Some(p) => {
                b = p;
                steps += 1;
            }
            None => return false,
        }
    }
    false
}

fn compute_idom(
    n: usize,
    entry: BlockId,
    preds: &[Vec<BlockId>],
    rpo: &[BlockId],
    rpo_index: &[usize],
    reachable: &[bool],
) -> Vec<Option<BlockId>> {
    let mut idom: Vec<Option<BlockId>> = vec![None; n];
    if entry >= n || !reachable[entry] {
        return idom;
    }
    idom[entry] = Some(entry);

    let intersect = |mut b1: BlockId, mut b2: BlockId, idom: &[Option<BlockId>]| -> BlockId {
        let mut guard = 0usize;
        while b1 != b2 && guard <= n * 2 {
            guard += 1;
            while rpo_index[b1] > rpo_index[b2] {
                match idom[b1] {
                    Some(p) if p != b1 => b1 = p,
                    _ => return entry,
                }
            }
            while rpo_index[b2] > rpo_index[b1] {
                match idom[b2] {
                    Some(p) if p != b2 => b2 = p,
                    _ => return entry,
                }
            }
        }
        b1
    };

    let mut changed = true;
    let mut iter_guard = 0usize;
    while changed && iter_guard < 128 {
        changed = false;
        iter_guard += 1;
        for &b in rpo {
            if b == entry {
                continue;
            }
            let mut new_idom: Option<BlockId> = None;
            for &p in &preds[b] {
                if !reachable[p] || idom[p].is_none() {
                    continue;
                }
                new_idom = match new_idom {
                    None => Some(p),
                    Some(cur) => Some(intersect(p, cur, &idom)),
                };
            }
            if new_idom.is_some() && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

fn compute_ipdom(n: usize, succs: &[Vec<BlockId>], reachable: &[bool]) -> Vec<Option<BlockId>> {
    // Reversed graph with virtual exit node `vexit = n`
    let vexit = n;
    let total = n + 1;
    let mut rev_succs = vec![Vec::new(); total];
    let mut rev_preds = vec![Vec::new(); total];

    for u in 0..n {
        if !reachable[u] {
            continue;
        }
        if succs[u].is_empty() {
            rev_succs[vexit].push(u);
            rev_preds[u].push(vexit);
        } else {
            for &v in &succs[u] {
                if reachable[v] {
                    rev_succs[v].push(u);
                    rev_preds[u].push(v);
                }
            }
        }
    }

    // Connect unreachable-from-vexit loops (infinite loops) so every reachable node gets a post-dom
    let mut rev_reach = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let dfs_from = |start: BlockId,
                        rev_succs: &[Vec<BlockId>],
                        rev_reach: &mut [bool],
                        postorder: &mut Vec<BlockId>| {
        let mut stack = vec![(start, 0usize)];
        rev_reach[start] = true;
        while let Some((u, idx)) = stack.last_mut() {
            let uid = *u;
            if *idx < rev_succs[uid].len() {
                let v = rev_succs[uid][*idx];
                *idx += 1;
                if !rev_reach[v] {
                    rev_reach[v] = true;
                    stack.push((v, 0));
                }
            } else {
                postorder.push(uid);
                stack.pop();
            }
        }
    };
    dfs_from(vexit, &rev_succs, &mut rev_reach, &mut postorder);
    for u in (0..n).rev() {
        if reachable[u] && !rev_reach[u] {
            rev_succs[vexit].push(u);
            rev_preds[u].push(vexit);
            dfs_from(u, &rev_succs, &mut rev_reach, &mut postorder);
        }
    }

    let mut rev_rpo = postorder;
    rev_rpo.reverse();
    let mut rev_rpo_idx = vec![usize::MAX; total];
    for (i, &b) in rev_rpo.iter().enumerate() {
        rev_rpo_idx[b] = i;
    }

    let raw = compute_idom(total, vexit, &rev_preds, &rev_rpo, &rev_rpo_idx, &rev_reach);
    let mut ipdom = vec![None; n];
    for i in 0..n {
        ipdom[i] = raw[i].filter(|&p| p < n);
    }
    ipdom
}

fn tarjan_scc(n: usize, succs: &[Vec<BlockId>], reachable: &[bool]) -> Vec<Vec<BlockId>> {
    struct State {
        index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<BlockId>,
        sccs: Vec<Vec<BlockId>>,
    }

    let mut st = State {
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        sccs: Vec::new(),
    };

    // Iterative Tarjan SCC to prevent stack overflow on deep 2000-block CFGs
    for start in 0..n {
        if !reachable[start] || st.indices[start].is_some() {
            continue;
        }
        let mut call_stack: Vec<(BlockId, usize)> = vec![(start, 0)];
        st.indices[start] = Some(st.index);
        st.lowlink[start] = st.index;
        st.index += 1;
        st.stack.push(start);
        st.on_stack[start] = true;

        while let Some((v, next_i)) = call_stack.last_mut() {
            let vid = *v;
            if *next_i < succs[vid].len() {
                let w = succs[vid][*next_i];
                *next_i += 1;
                if !reachable[w] {
                    continue;
                }
                if st.indices[w].is_none() {
                    st.indices[w] = Some(st.index);
                    st.lowlink[w] = st.index;
                    st.index += 1;
                    st.stack.push(w);
                    st.on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if st.on_stack[w] {
                    st.lowlink[vid] = st.lowlink[vid].min(st.indices[w].unwrap());
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    st.lowlink[parent] = st.lowlink[parent].min(st.lowlink[vid]);
                }
                if Some(st.lowlink[vid]) == st.indices[vid] {
                    let mut comp = Vec::new();
                    while let Some(w) = st.stack.pop() {
                        st.on_stack[w] = false;
                        comp.push(w);
                        if w == vid {
                            break;
                        }
                    }
                    st.sccs.push(comp);
                }
            }
        }
    }

    st.sccs
}
