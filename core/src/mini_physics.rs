//! Mini physics of the predictor in Rust (port of `PhysSim.run` in
//! src/simulation/mini_physics.py; docs/nucleo-rust.md, stage 3).
//!
//! `phys_run(args)` takes the arrays the Python class derives (same ones the
//! numba kernel gets) as C-contiguous float64 / int64 buffers in a dict and
//! returns the reports as float64 bytes (`np.frombuffer` on the Python side).
//!
//! The look-ahead union is a disjoint union of independent sub-networks, so
//! the run is split in `blocks` (contiguous movement and dir ranges) and each
//! block is simulated for the whole horizon before the next one: its working
//! set stays in cache and, within a block, every array element follows the
//! numpy accumulation order. Only the three scalar totals per report are
//! summed across blocks. Threads: `threads` (default 1) distributes blocks
//! with std threads; training parallelises by process, so leave it at 1.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

fn buf_f(d: &Bound<'_, PyDict>, k: &str) -> PyResult<Vec<f64>> {
    let o = d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?;
    let b = PyBuffer::<f64>::get(&o).map_err(|e| PyValueError::new_err(format!("{k}: {e}")))?;
    if !b.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{k}: not C-contiguous")));
    }
    b.to_vec(o.py())
}

fn buf_i(d: &Bound<'_, PyDict>, k: &str) -> PyResult<Vec<i64>> {
    let o = d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?;
    let b = PyBuffer::<i64>::get(&o).map_err(|e| PyValueError::new_err(format!("{k}: {e}")))?;
    if !b.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{k}: not C-contiguous")));
    }
    b.to_vec(o.py())
}

fn num(d: &Bound<'_, PyDict>, k: &str) -> PyResult<f64> {
    d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?.extract()
}

struct In {
    t: usize,
    nm: usize,
    nd: usize,
    n_arr: usize,    // steps of arr0 (columns of arr0_t)
    n_ext: usize,    // columns of ext_in
    n_allow: usize,  // columns of ext_allow
    report_every: usize,
    dt: f64,
    t_box: f64,
    flow_tau: f64,
    record: bool,
    has_in: bool,
    has_allow: bool,
    mf: Vec<i64>,
    mt: Vec<i64>,
    lanes: Vec<f64>,
    q0: Vec<f64>,
    arr0: Vec<f64>,  // [n_rows, n_arr], row of movement m = arr0_row[m]
    arr0_row: Vec<i64>,
    moving0: Vec<f64>,
    loose0: Vec<f64>,
    flow0: Vec<f64>,
    sink: Vec<f64>,
    share: Vec<f64>,
    fp_s: Vec<f64>,
    fp_m: Vec<f64>,
    src_dt: Vec<f64>,
    half: Vec<f64>,
    mv_sat: Vec<f64>,
    dir_sat: Vec<f64>,
    lag: Vec<i64>,
    n_jam: Vec<f64>,
    n0: Vec<f64>,
    dir_tt: Vec<f64>,
    dir_len: Vec<f64>,
    dir_room: Vec<f64>,
    loose_rate: Vec<f64>,
    pr_o: Vec<i64>,
    pr_m: Vec<i64>,
    bx_o: Vec<i64>,
    bx_m: Vec<i64>,
    ext_in: Vec<f64>,
    ext_col: Vec<i64>,
    ext_allow: Vec<f64>,
    allow_col: Vec<i64>,
    g: Vec<f64>,
    blk_mv: Vec<i64>,
    blk_dir: Vec<i64>,
}

/// Output of one block: slices are written in the global arrays by the caller.
struct BlockOut {
    stopped: Vec<f64>,  // [nrep, nd_b]
    moving: Vec<f64>,   // [nrep, nd_b]
    movveh: Vec<f64>,   // [nrep, nd_b]
    spill: Vec<f64>,    // [nrep, nd_b]
    queued: Vec<f64>,   // [nrep, nm_b]
    scal: Vec<f64>,     // [nrep, 3]
    rec_in: Vec<f64>,   // [T, nd_b] (record only)
    rec_allow: Vec<f64>,
}

fn bincount_pairs(local: &[(u32, u32)], src: &[f64], dst: &mut [f64]) {
    // dst[m] += src[o] for each pair (o, m), in pair order
    for &(o, m) in local {
        dst[m as usize] += src[o as usize];
    }
}

fn run_block(a: &In, b: usize, pr: &[(u32, u32)], bx: &[(u32, u32)]) -> BlockOut {
    let (m0, m1) = (a.blk_mv[b] as usize, a.blk_mv[b + 1] as usize);
    let (d0, d1) = (a.blk_dir[b] as usize, a.blk_dir[b + 1] as usize);
    let (nm, nd, t) = (m1 - m0, d1 - d0, a.t);
    let dt = a.dt;
    let nrep = t / a.report_every;
    let mf: Vec<usize> = a.mf[m0..m1].iter().map(|&x| x as usize - d0).collect();
    let mt: Vec<i64> = a.mt[m0..m1].iter().map(|&x| if x >= 0 { x - d0 as i64 } else { -1 }).collect();
    let mt_ok: Vec<bool> = mt.iter().map(|&x| x >= 0).collect();
    let mt_c: Vec<usize> = mt.iter().map(|&x| if x >= 0 { x as usize } else { 0 }).collect();
    let lanes = &a.lanes[d0..d1];
    let sink = &a.sink[d0..d1];
    let share = &a.share[m0..m1];
    let fp_s = &a.fp_s[d0..d1];
    let fp_m = &a.fp_m[d0..d1];
    let src_dt = &a.src_dt[d0..d1];
    let half = &a.half[m0..m1];
    let mv_sat = &a.mv_sat[m0..m1];
    let dir_sat = &a.dir_sat[d0..d1];
    let lag = &a.lag[d0..d1];
    let n_jam = &a.n_jam[d0..d1];
    let n0 = &a.n0[d0..d1];
    let dir_tt = &a.dir_tt[d0..d1];
    let dir_len = &a.dir_len[d0..d1];
    let dir_room = &a.dir_room[d0..d1];
    let loose_rate = &a.loose_rate[d0..d1];

    // arrivals of the block's movements, [nm_b, n_arr] contiguous (cache friendly)
    let mut arr0_l = Vec::with_capacity(nm * a.n_arr);
    for m in 0..nm {
        let r = a.arr0_row[m0 + m] as usize;
        arr0_l.extend_from_slice(&a.arr0[r * a.n_arr..(r + 1) * a.n_arr]);
    }
    let g_b = &a.g[m0 * t..m1 * t];   // [nm_b, T]
    let mut q = a.q0[m0..m1].to_vec();
    let mut moving = a.moving0[d0..d1].to_vec();
    let mut loose = a.loose0[d0..d1].to_vec();
    let mut flow = a.flow0[m0..m1].to_vec();
    let mut buf = vec![0.0f64; (t + 2) * nd];
    let mut hist = vec![0.0f64; (t + 1) * nd];
    let mut cum_in = vec![0.0f64; nd];
    let mut cum_out = vec![0.0f64; nd];
    let mut spill_max = vec![0.0f64; nd];
    let (mut qp, mut qc, mut want) = (vec![0.0; nm], vec![0.0; nm], vec![0.0; nm]);
    let (mut arr, mut d) = (vec![0.0; nm], vec![0.0; nm]);
    let (mut tot, mut req, mut infl, mut outv, mut qd) =
        (vec![0.0; nd], vec![0.0; nd], vec![0.0; nd], vec![0.0; nd], vec![0.0; nd]);
    let (mut ex_sink, mut arrb, mut out_loose, mut accum) =
        (vec![0.0; nd], vec![0.0; nd], vec![0.0; nd], vec![0.0; nd]);
    let (mut allow, mut scale, mut new, mut qlen) = (vec![0.0; nd], vec![0.0; nd], vec![0.0; nd], vec![0.0; nd]);
    let mut o = BlockOut {
        stopped: vec![0.0; nrep * nd],
        moving: vec![0.0; nrep * nd],
        movveh: vec![0.0; nrep * nd],
        spill: vec![0.0; nrep * nd],
        queued: vec![0.0; nrep * nm],
        scal: vec![0.0; nrep * 3],
        rec_in: if a.record { vec![0.0; t * nd] } else { Vec::new() },
        rec_allow: if a.record { vec![0.0; t * nd] } else { Vec::new() },
    };
    // exact-length slices: lets the compiler drop most bounds checks in the loops below
    let (q, flow, want, qp, qc, arr, d) =
        (&mut q[..nm], &mut flow[..nm], &mut want[..nm], &mut qp[..nm], &mut qc[..nm], &mut arr[..nm], &mut d[..nm]);
    let (moving, loose, cum_in, cum_out, spill_max) =
        (&mut moving[..nd], &mut loose[..nd], &mut cum_in[..nd], &mut cum_out[..nd], &mut spill_max[..nd]);
    let (tot, req, infl, outv, qd) =
        (&mut tot[..nd], &mut req[..nd], &mut infl[..nd], &mut outv[..nd], &mut qd[..nd]);
    let (ex_sink, arrb, out_loose, accum) =
        (&mut ex_sink[..nd], &mut arrb[..nd], &mut out_loose[..nd], &mut accum[..nd]);
    let (allow, scale, new, qlen) = (&mut allow[..nd], &mut scale[..nd], &mut new[..nd], &mut qlen[..nd]);
    let (mf, mt_ok, mt_c) = (&mf[..nm], &mt_ok[..nm], &mt_c[..nm]);
    let fk = (dt / a.flow_tau).min(1.0);
    let (mut exits, mut dq, mut dm) = (0.0f64, 0.0f64, 0.0f64);
    let mut rep = 0usize;

    for s in 0..t {
        // arrivals at the lines
        for k in 0..nd {
            let av = buf[s * nd + k];
            ex_sink[k] = av * sink[k];
            arrb[k] = av - ex_sink[k];
            accum[k] = 0.0;
        }
        for m in 0..nm {
            let mut x = arrb[mf[m]] * share[m];
            if s < a.n_arr {
                x += arr0_l[m * a.n_arr + s];
            }
            arr[m] = x;
            accum[mf[m]] += x;
            qp[m] = 0.0;
            qc[m] = 0.0;
        }
        for k in 0..nd {
            moving[k] = (moving[k] - (accum[k] + ex_sink[k])).max(0.0);
        }
        for m in 0..nm {
            q[m] += arr[m];
        }
        for k in 0..nd {
            out_loose[k] = loose[k] * loose_rate[k];
            loose[k] -= out_loose[k];
        }
        // capacity: saturation x green x gaps x box
        bincount_pairs(pr, flow, qp);
        bincount_pairs(bx, flow, qc);
        for k in 0..nd {
            tot[k] = 0.0;
            req[k] = 0.0;
            infl[k] = 0.0;
            outv[k] = 0.0;
            qd[k] = 0.0;
        }
        for m in 0..nm {
            // nothing queued or no green: want = 0 whatever the multiplier (skips the exp)
            let w = if q[m] <= 0.0 || g_b[m * t + s] <= 0.0 {
                0.0
            } else {
                let mult = if qp[m] == 0.0 && qc[m] == 0.0 { 1.0 } else { (-qp[m] * half[m] - a.t_box * qc[m]).exp() };
                q[m].min(mv_sat[m] * g_b[m * t + s] * mult * dt)
            };
            want[m] = w;
            tot[mf[m]] += w;
        }
        for m in 0..nm {
            let k = mf[m];
            let lim = dir_sat[k] * dt;
            let sc = if tot[k] > lim { lim / if tot[k] > 0.0 { tot[k] } else { 1.0 } } else { 1.0 };
            want[m] *= sc;
        }
        // receiving capacity
        for k in 0..nd {
            let lim = dir_sat[k] * dt;
            let idx = s as i64 - lag[k];
            let lagged = if idx >= 0 { hist[idx as usize * nd + k] } else { 0.0 };
            let mut al = (n_jam[k] - (n0[k] + cum_in[k] - lagged)).max(0.0).min(lim);
            if a.has_allow {
                let c = a.allow_col[d0 + k];
                if c >= 0 {
                    let fa = a.ext_allow[s * a.n_allow + c as usize];
                    if !fa.is_nan() {
                        al = fa;
                    }
                }
            }
            allow[k] = al;
        }
        for m in 0..nm {
            if mt_ok[m] {
                req[mt_c[m]] += want[m];
            }
        }
        for k in 0..nd {
            scale[k] = if req[k] > allow[k] { allow[k] / if req[k] > 0.0 { req[k] } else { 1.0 } } else { 1.0 };
        }
        let (mut s_ex, mut s_ol, mut s_dx) = (0.0f64, 0.0f64, 0.0f64);
        for m in 0..nm {
            d[m] = want[m] * if mt_ok[m] { scale[mt_c[m]] } else { 1.0 };
            q[m] -= d[m];
            flow[m] += (d[m] / dt - flow[m]) * fk;
            if mt_ok[m] {
                infl[mt_c[m]] += d[m];
            } else {
                s_dx += d[m];
            }
            outv[mf[m]] += d[m];
        }
        for k in 0..nd {
            s_ex += ex_sink[k];
            s_ol += out_loose[k];
        }
        exits += (s_ex + s_ol) + s_dx;
        for k in 0..nd {
            let mut ext = src_dt[k];
            if a.has_in {
                let c = a.ext_col[d0 + k];
                if c >= 0 {
                    let ei = a.ext_in[s * a.n_ext + c as usize];
                    if !ei.is_nan() {
                        ext = ei;
                    }
                }
            }
            new[k] = infl[k] + ext;
            cum_in[k] += new[k];
            cum_out[k] += (outv[k] + ex_sink[k]) + out_loose[k];
            hist[(s + 1) * nd + k] = cum_out[k];
        }
        for m in 0..nm {
            qd[mf[m]] += q[m];
        }
        // schedule: travel time shortened by the queue
        for k in 0..nd {
            qlen[k] = fp_s[k] * qd[k] / lanes[k];
            let tau = dir_tt[k] * (1.0 - qlen[k] / dir_len[k].max(1.0)).max(0.0).min(1.0) / dt;
            let tf = tau.floor();
            let frac = tau - tf;
            let i0 = (s + 1 + tf as usize).min(t + 1);
            let i1 = (i0 + 1).min(t + 1);
            buf[i0 * nd + k] += new[k] * (1.0 - frac);
            buf[i1 * nd + k] += new[k] * frac;
            moving[k] += new[k];
            let r = qlen[k] / dir_room[k].max(1.0);
            if r > spill_max[k] {
                spill_max[k] = r;
            }
        }
        if a.record {
            o.rec_in[s * nd..(s + 1) * nd].copy_from_slice(new);
            o.rec_allow[s * nd..(s + 1) * nd].copy_from_slice(allow);
        }
        let sq: f64 = q.iter().sum();
        let mut sm = 0.0f64;
        let mut sl = 0.0f64;
        for k in 0..nd {
            sm += moving[k];
            sl += loose[k];
        }
        dq += sq * dt;
        dm += (sm + sl) * dt;
        if (s + 1) % a.report_every == 0 && rep < nrep {
            for k in 0..nd {
                o.stopped[rep * nd + k] = fp_s[k] * qd[k];
                o.moving[rep * nd + k] = fp_m[k] * (moving[k] + loose[k]);
                o.movveh[rep * nd + k] = moving[k] + loose[k];
                o.spill[rep * nd + k] = spill_max[k];
                spill_max[k] = 0.0;
            }
            o.queued[rep * nm..(rep + 1) * nm].copy_from_slice(q);
            o.scal[rep * 3] = exits;
            o.scal[rep * 3 + 1] = dq;
            o.scal[rep * 3 + 2] = dm;
            rep += 1;
            exits = 0.0;
            dq = 0.0;
            dm = 0.0;
        }
    }
    o
}

fn bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    // SAFETY: f64 -> u8 view of the same memory, alignment 1.
    let s = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    PyBytes::new(py, s)
}

fn pairs_by_block(a: &In, from: &[i64], to: &[i64], nb: usize) -> Vec<Vec<(u32, u32)>> {
    // (o, m) local to the block of m; `to` = m, `from` = o. o must be in the same block.
    let mut out: Vec<Vec<(u32, u32)>> = vec![Vec::new(); nb];
    let mut b = 0usize;
    for (&o, &m) in from.iter().zip(to.iter()) {
        // consecutive pairs mostly stay in the same block: advance / rewind linearly
        while (m as i64) < a.blk_mv[b] {
            b -= 1;
        }
        while (m as i64) >= a.blk_mv[b + 1] {
            b += 1;
        }
        let base = a.blk_mv[b];
        out[b].push(((o - base) as u32, (m - base) as u32));
    }
    out
}

/// phys_run(args: dict) -> dict of float64 bytes (see mini_physics.py `_run_rust`).
#[pyfunction]
pub fn phys_run<'py>(py: Python<'py>, args: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyDict>> {
    let t = num(args, "T")? as usize;
    let nm = num(args, "nm")? as usize;
    let nd = num(args, "nd")? as usize;
    let has_in = num(args, "has_ext_in")? != 0.0;
    let has_allow = num(args, "has_ext_allow")? != 0.0;
    let ext_in = if has_in { buf_f(args, "ext_in")? } else { Vec::new() };
    let ext_allow = if has_allow { buf_f(args, "ext_allow")? } else { Vec::new() };
    let arr0 = buf_f(args, "arr0")?;
    let a = In {
        t,
        nm,
        nd,
        n_arr: num(args, "n_arr")? as usize,
        n_ext: num(args, "n_ext_cols")? as usize,
        n_allow: num(args, "n_allow_cols")? as usize,
        report_every: num(args, "report_every")? as usize,
        dt: num(args, "dt")?,
        t_box: num(args, "t_box")?,
        flow_tau: num(args, "flow_tau")?,
        record: num(args, "record")? != 0.0,
        has_in,
        has_allow,
        mf: buf_i(args, "mf")?,
        mt: buf_i(args, "mt")?,
        lanes: buf_f(args, "lanes")?,
        q0: buf_f(args, "q0")?,
        arr0,
        arr0_row: buf_i(args, "arr0_row")?,
        moving0: buf_f(args, "moving0")?,
        loose0: buf_f(args, "loose0")?,
        flow0: buf_f(args, "flow0")?,
        sink: buf_f(args, "sink")?,
        share: buf_f(args, "share")?,
        fp_s: buf_f(args, "fp_s")?,
        fp_m: buf_f(args, "fp_m")?,
        src_dt: buf_f(args, "src_dt")?,
        half: buf_f(args, "half")?,
        mv_sat: buf_f(args, "mv_sat")?,
        dir_sat: buf_f(args, "dir_sat")?,
        lag: buf_i(args, "lag")?,
        n_jam: buf_f(args, "n_jam")?,
        n0: buf_f(args, "n0")?,
        dir_tt: buf_f(args, "dir_tt")?,
        dir_len: buf_f(args, "dir_len")?,
        dir_room: buf_f(args, "dir_room")?,
        loose_rate: buf_f(args, "loose_rate")?,
        pr_o: buf_i(args, "pr_o")?,
        pr_m: buf_i(args, "pr_m")?,
        bx_o: buf_i(args, "bx_o")?,
        bx_m: buf_i(args, "bx_m")?,
        ext_in,
        ext_col: buf_i(args, "ext_col")?,
        ext_allow,
        allow_col: buf_i(args, "allow_col")?,
        g: buf_f(args, "g")?,
        blk_mv: buf_i(args, "blk_mv")?,
        blk_dir: buf_i(args, "blk_dir")?,
    };
    let threads = (num(args, "threads")? as usize).max(1);
    if a.report_every == 0 || a.nm != nm || a.nd != nd || a.g.len() != t * nm || a.mf.len() != nm || a.mt.len() != nm {
        return Err(PyValueError::new_err("phys_run: inconsistent sizes"));
    }
    let nb = a.blk_mv.len() - 1;
    let pr = pairs_by_block(&a, &a.pr_o, &a.pr_m, nb);
    let bx = pairs_by_block(&a, &a.bx_o, &a.bx_m, nb);
    let outs: Vec<BlockOut> = py.detach(|| {
        if threads <= 1 || nb <= 1 {
            (0..nb).map(|b| run_block(&a, b, &pr[b], &bx[b])).collect()
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Option<BlockOut>>> = (0..nb).map(|_| std::sync::Mutex::new(None)).collect();
            std::thread::scope(|sc| {
                for _ in 0..threads.min(nb) {
                    sc.spawn(|| loop {
                        let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if b >= nb {
                            break;
                        }
                        *slots[b].lock().unwrap() = Some(run_block(&a, b, &pr[b], &bx[b]));
                    });
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
        }
    });
    // assemble [nrep, nd] / [nrep, nm] arrays from the blocks
    let nrep = t / a.report_every;
    let mut stopped = vec![0.0; nrep * nd];
    let mut moving = vec![0.0; nrep * nd];
    let mut movveh = vec![0.0; nrep * nd];
    let mut spill = vec![0.0; nrep * nd];
    let mut queued = vec![0.0; nrep * nm];
    let mut scal = vec![0.0; nrep * 3];
    let mut rec_in = if a.record { vec![0.0; t * nd] } else { Vec::new() };
    let mut rec_allow = if a.record { vec![0.0; t * nd] } else { Vec::new() };
    for (b, o) in outs.iter().enumerate() {
        let (m0, m1) = (a.blk_mv[b] as usize, a.blk_mv[b + 1] as usize);
        let (d0, d1) = (a.blk_dir[b] as usize, a.blk_dir[b + 1] as usize);
        let (nmb, ndb) = (m1 - m0, d1 - d0);
        for r in 0..nrep {
            stopped[r * nd + d0..r * nd + d1].copy_from_slice(&o.stopped[r * ndb..(r + 1) * ndb]);
            moving[r * nd + d0..r * nd + d1].copy_from_slice(&o.moving[r * ndb..(r + 1) * ndb]);
            movveh[r * nd + d0..r * nd + d1].copy_from_slice(&o.movveh[r * ndb..(r + 1) * ndb]);
            spill[r * nd + d0..r * nd + d1].copy_from_slice(&o.spill[r * ndb..(r + 1) * ndb]);
            queued[r * nm + m0..r * nm + m1].copy_from_slice(&o.queued[r * nmb..(r + 1) * nmb]);
            for j in 0..3 {
                scal[r * 3 + j] += o.scal[r * 3 + j];
            }
        }
        if a.record {
            for s in 0..t {
                rec_in[s * nd + d0..s * nd + d1].copy_from_slice(&o.rec_in[s * ndb..(s + 1) * ndb]);
                rec_allow[s * nd + d0..s * nd + d1].copy_from_slice(&o.rec_allow[s * ndb..(s + 1) * ndb]);
            }
        }
    }
    let out = PyDict::new(py);
    out.set_item("stopped", bytes(py, &stopped))?;
    out.set_item("moving", bytes(py, &moving))?;
    out.set_item("moving_veh", bytes(py, &movveh))?;
    out.set_item("spill", bytes(py, &spill))?;
    out.set_item("queued", bytes(py, &queued))?;
    out.set_item("scal", bytes(py, &scal))?;
    if a.record {
        out.set_item("inflow", bytes(py, &rec_in))?;
        out.set_item("allow", bytes(py, &rec_allow))?;
    }
    Ok(out)
}

/// Port of `green_timeline_fast` (src/simulation/mini_physics.py): effective green fraction
/// of each stage in each step of `dt` s, as float64 bytes [steps, max(n, 1)] (C order).
#[pyfunction]
#[pyo3(signature = (stage, interval, t_in, greens, pending, yellow, all_red, horizon_s, plans_at, lost_s, yellow_used_s, dt))]
#[allow(clippy::too_many_arguments)]
pub fn green_timeline<'py>(
    py: Python<'py>, stage: usize, interval: i64, t_in: f64, greens: Vec<f64>, pending: Option<Vec<f64>>,
    yellow: f64, all_red: f64, horizon_s: f64, plans_at: Vec<(f64, Vec<f64>)>, lost_s: f64,
    yellow_used_s: f64, dt: f64,
) -> PyResult<Bound<'py, PyBytes>> {
    let n = greens.len();
    let steps = (horizon_s / dt).round_ties_even() as usize;   // Python round(): half to even
    let w = n.max(1);
    let mut out = vec![0.0f64; steps * w];
    let overlap = |j: usize, a: f64, b: f64| -> f64 {
        let (e0, e1) = (j as f64 * dt, (j + 1) as f64 * dt);
        (e1.min(b) - e0.max(a)).max(0.0).min(dt)
    };
    if n < 2 {
        if interval == 0 {
            let a = (lost_s - t_in).max(0.0);
            for j in 0..steps {
                out[j * w] = overlap(j, a, 1e18) / dt;
            }
        }
        return Ok(bytes(py, &out));
    }
    let mut greens = greens;
    let mut pending = pending;
    let mut sets = plans_at;
    sets.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut iv: Vec<(usize, f64, f64)> = Vec::new();
    let mut t = -t_in;
    let (mut st, mut it) = (stage, interval);
    let mut first = true;
    let mut guard = 0;
    while t < horizon_s && guard < 10000 {
        guard += 1;
        if it == 0 {
            let g = *greens.get(st).ok_or_else(|| PyValueError::new_err("green_timeline: stage out of range"))?;
            iv.push((st, t + lost_s, t + g + yellow_used_s));
            t += g;
            it = 1;
            first = false;
            continue;
        }
        if it == 1 {
            if first {
                iv.push((st, t, t + yellow_used_s));
            }
            t += yellow;
            it = 2;
            first = false;
        } else {
            first = false;
            t += all_red;
            st = (st + 1) % n;
            if st == 0 {
                for (s_at, pl) in &sets {
                    if *s_at < t - 1e-9 {
                        pending = Some(pl.clone());
                    }
                }
                sets.retain(|(s_at, _)| *s_at >= t - 1e-9);
                if let Some(p) = pending.take() {
                    greens = p;
                }
            }
            it = 0;
        }
    }
    for (st_, a, b) in iv {
        let (a, b) = (a.max(0.0), b.min(horizon_s));
        if b <= a {
            continue;
        }
        if st_ >= w {
            return Err(PyValueError::new_err("green_timeline: stage out of range"));
        }
        for j in 0..steps {
            out[j * w + st_] += overlap(j, a, b) / dt;
        }
    }
    Ok(bytes(py, &out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One dir, one movement leaving the network: the queue discharges at the saturation flow
    /// and every vehicle is counted once in `exits`.
    #[test]
    fn single_movement_conserves_vehicles() {
        let (t, nm, nd) = (60usize, 1usize, 1usize);
        let a = In {
            t, nm, nd, n_arr: 0, n_ext: 0, n_allow: 0, report_every: 60, dt: 1.0, t_box: 1.5,
            flow_tau: 15.0, record: true, has_in: false, has_allow: false,
            mf: vec![0], mt: vec![-1], lanes: vec![1.0], q0: vec![10.0], arr0: vec![], arr0_row: vec![0],
            moving0: vec![0.0], loose0: vec![0.0], flow0: vec![0.0], sink: vec![0.0], share: vec![1.0],
            fp_s: vec![6.5], fp_m: vec![12.0], src_dt: vec![0.0], half: vec![1.0], mv_sat: vec![0.5],
            dir_sat: vec![1.0], lag: vec![5], n_jam: vec![100.0], n0: vec![10.0], dir_tt: vec![10.0],
            dir_len: vec![100.0], dir_room: vec![100.0], loose_rate: vec![0.1], pr_o: vec![], pr_m: vec![],
            bx_o: vec![], bx_m: vec![], ext_in: vec![], ext_col: vec![0], ext_allow: vec![], allow_col: vec![0],
            g: vec![1.0; t], blk_mv: vec![0, 1], blk_dir: vec![0, 1],
        };
        let o = run_block(&a, 0, &[], &[]);
        assert!((o.scal[0] - 10.0).abs() < 1e-9, "exits {}", o.scal[0]);
        assert!(o.queued[0].abs() < 1e-9);
        assert_eq!(o.stopped[0], 0.0);
        assert_eq!(o.rec_in.len(), t);
    }

    /// Red all along: nothing leaves, the queue stays and the stopped metres are fp_s x queue.
    #[test]
    fn red_keeps_the_queue() {
        let (t, nm, nd) = (30usize, 1usize, 1usize);
        let a = In {
            t, nm, nd, n_arr: 0, n_ext: 0, n_allow: 0, report_every: 30, dt: 1.0, t_box: 1.5,
            flow_tau: 15.0, record: false, has_in: false, has_allow: false,
            mf: vec![0], mt: vec![-1], lanes: vec![1.0], q0: vec![4.0], arr0: vec![], arr0_row: vec![0],
            moving0: vec![0.0], loose0: vec![0.0], flow0: vec![0.0], sink: vec![0.0], share: vec![1.0],
            fp_s: vec![6.5], fp_m: vec![12.0], src_dt: vec![0.0], half: vec![1.0], mv_sat: vec![0.5],
            dir_sat: vec![1.0], lag: vec![5], n_jam: vec![100.0], n0: vec![4.0], dir_tt: vec![10.0],
            dir_len: vec![100.0], dir_room: vec![100.0], loose_rate: vec![0.1], pr_o: vec![], pr_m: vec![],
            bx_o: vec![], bx_m: vec![], ext_in: vec![], ext_col: vec![0], ext_allow: vec![], allow_col: vec![0],
            g: vec![0.0; t], blk_mv: vec![0, 1], blk_dir: vec![0, 1],
        };
        let o = run_block(&a, 0, &[], &[]);
        assert_eq!(o.scal[0], 0.0);
        assert!((o.stopped[0] - 26.0).abs() < 1e-9);
    }
}
