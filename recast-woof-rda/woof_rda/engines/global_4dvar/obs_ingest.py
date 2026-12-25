#!/usr/bin/env python3
"""
Standalone, lean, 100% free-data global observation ingester for WOOF-RDA global_4dvar.

Decodes native NCEP DX-table BUFR feeds (GFS/GDAS prepbufr.nr, RAP prepbufr.nr,
GFS/GDAS gpsro.tm00.bufr_d.nr, and the GDAS aircraft dumps gdas.aircar / gdas.aircft
of NCAR ds351.0: the non-restricted prepbufr.nr holds no AIRCAR, MDCRS ACARS, message)
plus optional NDBC marine text feeds using
ecCodes (for embedded DX table metadata) and an inline compiled C bitstream
decoder (zero external DA frameworks).

Produces five compact, station/profile-ID-disjoint (75% train / 25% withheld,
overlap == 0) global observation bundles inside the output directory:
  - global_raob.npz
  - global_aircraft.npz
  - global_sfc.npz
  - global_satwnd.npz
  - global_gpsro.npz
and a full verification manifest:
  - global_obs_manifest.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import eccodes
import numpy as np

# ---------------------------------------------------------------------------
# Inline standalone C engine for NCEP DX-table BUFR bitstream decoding
# ---------------------------------------------------------------------------
_C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

#define MAX_CHILDREN 64
#define MISSING_DBL 1e30

typedef struct {
    int kind;       // 0=TableB, 1=TableD, 2=Op(F=2), 3=DRP(360001..360004)
    int fxy;
    int scale;
    int64_t ref;
    int bw;
    int is_char;
    int is_code_flag;
    int tag;        // semantic tag for fast extraction
    int drp_bits;   // for kind==3: 1, 8, or 16
    int op_x;
    int op_y;
    int n_children;
    int children[MAX_CHILDREN];
} Node;

// Semantic tags
enum {
    TAG_NONE = 0,
    TAG_SID, TAG_XOB, TAG_YOB, TAG_DHR, TAG_ELV, TAG_TYP, TAG_CAT, TAG_SAID, TAG_ACID,
    TAG_POB, TAG_PQM, TAG_QOB, TAG_QQM, TAG_TOB, TAG_TQM, TAG_TPC,
    TAG_ZOB, TAG_ZQM, TAG_UOB, TAG_VOB, TAG_WQM, TAG_PRSS, TAG_PMO,
    // Table D structural markers
    TAG_SEQ_PRSLEVEL, TAG_SEQ_PEV, TAG_SEQ_QEV, TAG_SEQ_TEV, TAG_SEQ_ZEV, TAG_SEQ_WEV,
    // GPSRO tags
    TAG_YEAR, TAG_MNTH, TAG_DAYS, TAG_HOUR, TAG_MINU, TAG_SECO,
    TAG_CLATH, TAG_CLONH, TAG_HEIT, TAG_ARFR, TAG_GPHTST, TAG_PRES,
    TAG_FOST, TAG_PTID, TAG_QFRO, TAG_PCCF,
    TAG_SEQ_ROSEQ1, TAG_SEQ_ROSEQ3, TAG_SEQ_ROSEQ4,
    // NCEP aircraft dump tags (NC004xxx: AIREP, PIREP, AMDAR, MDCRS ACARS, ...)
    TAG_PRLC, TAG_FLVL, TAG_PSAL, TAG_HMSL, TAG_FLVLST, TAG_TMDB, TAG_QMAT,
    TAG_WDIR, TAG_WSPD, TAG_QMWN, TAG_CLAT, TAG_CLON, TAG_ACRN, TAG_IALT,
    TAG_DDO, TAG_FFO, TAG_QIFN, TAG_QIFY, TAG_XDR, TAG_YDR, TAG_HRDR
};

typedef struct {
    const uint8_t *buf;
    size_t nbytes;
    size_t bitpos;
} BitReader;

static inline uint64_t read_bits(BitReader *br, int n) {
    if (n <= 0) return 0;
    uint64_t val = 0;
    int rem = n;
    while (rem > 0) {
        size_t bi = br->bitpos >> 3;
        int bo = (int)(br->bitpos & 7);
        if (bi >= br->nbytes) {
            br->bitpos += rem;
            return (n < 64) ? ((1ULL << n) - 1ULL) : ~0ULL;
        }
        int take = 8 - bo;
        if (take > rem) take = rem;
        uint8_t byte = br->buf[bi];
        val = (val << take) | ((byte >> (8 - bo - take)) & ((1U << take) - 1U));
        br->bitpos += take;
        rem -= take;
    }
    return val;
}

static inline void read_str(BitReader *br, int nbytes, char *out, int out_cap) {
    int i;
    for (i = 0; i < nbytes; i++) {
        uint8_t c = (uint8_t)read_bits(br, 8);
        if (i < out_cap - 1) out[i] = (char)c;
    }
    int end = (nbytes < out_cap - 1) ? nbytes : (out_cap - 1);
    out[end] = '\0';
    while (end > 0 && (out[end - 1] == ' ' || out[end - 1] == '\0')) {
        out[--end] = '\0';
    }
}

static const double POW10_NEG[] = {
    1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12
};
static const double POW10_POS[] = {
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12
};
static inline double scale_pow10(int sc) {
    if (sc >= 0 && sc <= 12) return POW10_NEG[sc];
    if (sc < 0 && -sc <= 12) return POW10_POS[-sc];
    return pow(10.0, (double)(-sc));
}
static inline int64_t ipow10(int p) {
    int64_t r = 1;
    for (int i = 0; i < p; i++) r *= 10;
    return r;
}

typedef struct {
    int32_t fam;       // 0=RAOB, 1=AIRCRAFT, 2=SFC, 3=SATWND; 11, 12: what NOAA refused of an aircraft or surface report
    double lat;
    double lon;
    double p_pa;
    double z_m;
    double elev_m;
    double T_k;
    double qv;
    double u;
    double v;
    double epoch;
    char station[16];
} PrepRec;

typedef struct {
    double lat;
    double lon;
    double z_m;
    double p_pa;
    double N_obs;
    double epoch;
    char station[24];
} RoRec;

typedef struct {
    PrepRec *data;
    size_t len;
    size_t cap;
} PrepVec;

typedef struct {
    RoRec *data;
    size_t len;
    size_t cap;
} RoVec;

static void prep_push(PrepVec *v, const PrepRec *r) {
    if (v->len == v->cap) {
        size_t nc = v->cap ? v->cap * 2 : 16384;
        v->data = (PrepRec *)realloc(v->data, nc * sizeof(PrepRec));
        v->cap = nc;
    }
    v->data[v->len++] = *r;
}

static void ro_push(RoVec *v, const RoRec *r) {
    if (v->len == v->cap) {
        size_t nc = v->cap ? v->cap * 2 : 16384;
        v->data = (RoRec *)realloc(v->data, nc * sizeof(RoRec));
        v->cap = nc;
    }
    v->data[v->len++] = *r;
}

// The next message of a file: 1 and its place and length, 0 at the end of the file, -1 when the file ends inside one.
static int next_message(const uint8_t *buf, size_t fsz, size_t *pos, size_t *mlen) {
    size_t left = 0;
    for (; *pos < fsz; (*pos)++) {
        left = fsz - *pos;
        if (memcmp(buf + *pos, "BUFR", left < 4 ? left : 4) == 0) break;
    }
    if (*pos >= fsz) return 0;
    if (left < 8) return -1;
    *mlen = ((size_t)buf[*pos+4] << 16) | ((size_t)buf[*pos+5] << 8) | buf[*pos+6];
    return (*mlen < 24 || *mlen > left) ? -1 : 1;
}
#define FILE_CUT_SHORT -9

// Satellite winds: the producer's confidence number (percent), QIFY where the file has it, else QIFN. The producers of all
// but the Meteosat winds have screened by QIFY already (80 and more; polar satellites, types 257 to 259, 60 and more).
// Meteosat winds stand in the file down to 0: 31 Mar 2023, 11-13 UTC, those below 80 are 6.3 m/s off the GFS analysis, the
// winds of 80 and more 3.6. A wind without a number is kept.
static double satwnd_min_confidence(double typ) { return (typ >= 257.0 && typ <= 259.0) ? 60.0 : 80.0; }
int g_satwnd_low_confidence = 0;

typedef struct {
    double qifn, qify;
    int add_w;
    int add_s;
    int op207;
    int fam;
    double cycle_epoch;
    double tmin;
    double tmax;
    char sid[16];
    char acid[16];
    double xob, yob, dhr, elv, typ, said;
    double cat;
    int in_pev, in_qev, in_tev, in_zev, in_wev;
    int pev_idx, qev_idx, tev_idx, zev_idx, wev_idx;
    double cur_pob, cur_pqm;
    double cur_qob, cur_qqm;
    double cur_tob, cur_tqm, cur_tpc;
    double cur_zob, cur_zqm;
    double cur_uob, cur_vob, cur_wqm;
    double cur_prss, cur_pmo;
    double lvl_pob, lvl_pqm;
    double lvl_qob, lvl_qqm;
    double lvl_tob, lvl_tqm, lvl_tpc;
    double lvl_tob_sens, lvl_tqm_sens;
    double lvl_zob, lvl_zqm;
    double lvl_uob, lvl_vob, lvl_wqm;
    double lvl_xdr, lvl_ydr, lvl_hrdr;
    double lvl_ddo, lvl_ffo;   // the wind as reported (direction, speed), for the WMO calm rule
    PrepVec *out;
} PrepCtx;

static void reset_level(PrepCtx *c) {
    c->cat = MISSING_DBL;
    c->lvl_pob = c->lvl_pqm = MISSING_DBL;
    c->lvl_qob = c->lvl_qqm = MISSING_DBL;
    c->lvl_tob = c->lvl_tqm = c->lvl_tpc = MISSING_DBL;
    c->lvl_tob_sens = c->lvl_tqm_sens = MISSING_DBL;
    c->lvl_zob = c->lvl_zqm = MISSING_DBL;
    c->lvl_uob = c->lvl_vob = c->lvl_wqm = MISSING_DBL;
    c->lvl_ddo = c->lvl_ffo = MISSING_DBL;
    c->lvl_xdr = c->lvl_ydr = c->lvl_hrdr = MISSING_DBL;
    c->cur_prss = c->cur_pmo = MISSING_DBL;
    c->pev_idx = c->qev_idx = c->tev_idx = c->zev_idx = c->wev_idx = 0;
}

static void push_prep(PrepCtx *c, int fam, double lat, double lon, double p_pa, double z_m, double T_k, double qv,
                      double u, double v, double epoch) {
    PrepRec rec;
    rec.fam = fam;
    rec.lat = lat;
    rec.lon = lon;
    rec.p_pa = p_pa;
    rec.z_m = z_m;
    rec.elev_m = (c->elv < MISSING_DBL * 0.5 && c->elv >= -450.0 && c->elv <= 6000.0) ? c->elv : NAN;
    rec.T_k = T_k;
    rec.qv = qv;
    rec.u = u;
    rec.v = v;
    rec.epoch = epoch;
    const char *st = c->sid;
    if (c->fam == 1 && c->acid[0] != '\0') st = c->acid;
    if (st[0] == '\0') {
        snprintf(rec.station, sizeof(rec.station), "S%d_%04d", c->fam, (int)(fabs(lat * 10.0) * 100.0 + fabs(lon * 10.0)) % 9999);
    } else {
        strncpy(rec.station, st, sizeof(rec.station) - 1);
        rec.station[sizeof(rec.station) - 1] = '\0';
    }
    prep_push(c->out, &rec);
}

// What NOAA refused of a report (fam + 10): its values with their marks above 3. The aircraft dumps and the buoy text hold
// the same reports without NOAA's marks; the caller keeps them from bringing these values back.
static int refused(double mark) { return mark < MISSING_DBL * 0.5 && mark > 3.0; }
static void emit_refused(PrepCtx *c, double lat, double lon, double epoch, double T_k) {
    int p_bad = refused(c->lvl_pqm);
    double p = (c->lvl_pob < MISSING_DBL * 0.5) ? c->lvl_pob * 100.0 : NAN;
    double t = NAN, u = NAN, v = NAN;
    if (c->lvl_tob_sens < MISSING_DBL * 0.5) {
        if (p_bad || (refused(c->lvl_tqm_sens) && !isfinite(T_k))) t = c->lvl_tob_sens + 273.15;
    } else if (c->lvl_tob < MISSING_DBL * 0.5 && (p_bad || refused(c->lvl_tqm))) t = c->lvl_tob + 273.15;
    if (c->lvl_uob < MISSING_DBL * 0.5 && c->lvl_vob < MISSING_DBL * 0.5 && (p_bad || refused(c->lvl_wqm))) { u = c->lvl_uob; v = c->lvl_vob; }
    if (isfinite(t) || isfinite(u) || (c->fam == 2 && p_bad)) push_prep(c, c->fam + 10, lat, lon, p, NAN, t, NAN, u, v, epoch);
}

static void emit_prep_level(PrepCtx *c) {
    if (c->yob >= MISSING_DBL * 0.5 || c->xob >= MISSING_DBL * 0.5 || c->dhr >= MISSING_DBL * 0.5) return;
    // a balloon's level has its own place and time in the file (XDR YDR HRDR)
    int own = c->fam == 0 && c->lvl_xdr < MISSING_DBL * 0.5 && c->lvl_ydr < MISSING_DBL * 0.5 && c->lvl_hrdr < MISSING_DBL * 0.5;
    double epoch = c->cycle_epoch + (own ? c->lvl_hrdr : c->dhr) * 3600.0;
    if (epoch < c->tmin || epoch > c->tmax) return;

    double lon = own ? c->lvl_xdr : c->xob;
    while (lon > 180.0) lon -= 360.0;
    while (lon < -180.0) lon += 360.0;
    double lat = own ? c->lvl_ydr : c->yob;
    if (lat < -90.0001 || lat > 90.0001) return;
    if (lat < -90.0) lat = -90.0;
    if (lat > 90.0) lat = 90.0;

    // Pressure (Pa)
    double p_pa = NAN;
    if (c->lvl_pob < MISSING_DBL * 0.5 && (c->lvl_pqm >= MISSING_DBL * 0.5 || c->lvl_pqm <= 3.0)) {
        p_pa = c->lvl_pob * 100.0;
    } else if (c->cur_prss < MISSING_DBL * 0.5) {
        p_pa = c->cur_prss;
    }
    if (isfinite(p_pa) && (p_pa < 100.0 || p_pa > 110000.0)) p_pa = NAN;
    if (c->fam == 2 && isfinite(p_pa) && (p_pa < 48000.0 || p_pa > 108500.0)) p_pa = NAN;
    // prepBUFR writes a surface report twice, mass (18x) and wind (28x), both with the pressure: take it once
    if (c->fam == 2 && c->typ < MISSING_DBL * 0.5 && c->typ >= 200.0) p_pa = NAN;

    // Specific humidity (kg/kg) from mg/kg
    double qv = NAN;
    if (c->lvl_qob < MISSING_DBL * 0.5 && (c->lvl_qqm >= MISSING_DBL * 0.5 || c->lvl_qqm <= 3.0)) {
        double qv_try = c->lvl_qob * 1e-6;
        if (qv_try >= 0.0 && qv_try <= 0.05) qv = qv_try;
    }

    // Sensible temperature (K): avoid virtual temp (TPC==8) if sensible event exists, else convert Tv -> T
    double T_k = NAN;
    if (c->lvl_tob_sens < MISSING_DBL * 0.5 && (c->lvl_tqm_sens >= MISSING_DBL * 0.5 || c->lvl_tqm_sens <= 3.0)) {
        T_k = c->lvl_tob_sens + 273.15;
    } else if (c->lvl_tob < MISSING_DBL * 0.5 && (c->lvl_tqm >= MISSING_DBL * 0.5 || c->lvl_tqm <= 3.0)) {
        double t_raw = c->lvl_tob + 273.15;
        if (c->lvl_tpc < MISSING_DBL * 0.5 && fabs(c->lvl_tpc - 8.0) < 0.5) {
            double qv_use = isfinite(qv) ? qv : 0.0;
            T_k = t_raw / (1.0 + 0.608 * qv_use);
        } else {
            T_k = t_raw;
        }
    }
    if (isfinite(T_k) && (T_k < 170.0 || T_k > 340.0)) T_k = NAN;

    // Geopotential height (m)
    double z_m = NAN;
    if (c->lvl_zob < MISSING_DBL * 0.5 && (c->lvl_zqm >= MISSING_DBL * 0.5 || c->lvl_zqm <= 3.0)) {
        if (c->lvl_zob >= -500.0 && c->lvl_zob <= 60000.0) z_m = c->lvl_zob;
    }

    // Wind (m/s)
    double u = NAN, v = NAN;
    if (c->lvl_uob < MISSING_DBL * 0.5 && c->lvl_vob < MISSING_DBL * 0.5 &&
        (c->lvl_wqm >= MISSING_DBL * 0.5 || c->lvl_wqm <= 3.0)
        // WMO code table 0 11 001: direction 0 is calm; a reported direction of 0 with a speed is no wind
        && !(c->fam == 1 && c->lvl_ddo < MISSING_DBL * 0.5 && c->lvl_ddo == 0.0
             && c->lvl_ffo < MISSING_DBL * 0.5 && c->lvl_ffo > 0.0)) {
        if (fabs(c->lvl_uob) <= 160.0 && fabs(c->lvl_vob) <= 160.0) {
            u = c->lvl_uob;
            v = c->lvl_vob;
        }
    }

    if (c->fam == 1 || c->fam == 2) emit_refused(c, lat, lon, epoch, T_k);

    if (c->fam == 0) { // RAOB
        if (!isfinite(p_pa)) return;
        if (!isfinite(T_k) && !isfinite(qv) && !isfinite(u) && !isfinite(z_m)) return;
    } else if (c->fam == 1) { // AIRCRAFT
        if (!isfinite(p_pa)) return;
        if (!isfinite(T_k) && !isfinite(u)) return;
    } else if (c->fam == 2) { // SFC
        if (!isfinite(p_pa) && !isfinite(T_k) && !isfinite(qv) && !isfinite(u)) return;
    } else if (c->fam == 3) { // SATWND
        if (!isfinite(p_pa) || !isfinite(u) || !isfinite(v)) return;
    }

    push_prep(c, c->fam, lat, lon, p_pa, z_m, T_k, qv, u, v, epoch);
}

static void exec_prep(const Node *nodes, int node_idx, BitReader *br, PrepCtx *c) {
    const Node *nd = &nodes[node_idx];
    if (nd->kind == 2) {
        if (nd->op_x == 1) c->add_w = (nd->op_y == 0) ? 0 : (nd->op_y - 128);
        else if (nd->op_x == 2) c->add_s = (nd->op_y == 0) ? 0 : (nd->op_y - 128);
        else if (nd->op_x == 7) c->op207 = nd->op_y;
        return;
    }
    if (nd->kind == 0) {
        if (nd->is_char) {
            char tmp[32];
            read_str(br, nd->bw / 8, tmp, sizeof(tmp));
            if (nd->tag == TAG_SID) { strncpy(c->sid, tmp, 15); c->sid[15] = '\0'; }
            else if (nd->tag == TAG_ACID) { strncpy(c->acid, tmp, 15); c->acid[15] = '\0'; }
            return;
        }
        int w = nd->bw;
        int sc = nd->scale;
        int64_t rf = nd->ref;
        if (!nd->is_code_flag) {
            w += c->add_w + (c->op207 > 0 ? ((10 * c->op207 + 2) / 3) : 0);
            sc += c->add_s + c->op207;
            if (c->op207 > 0) rf *= ipow10(c->op207);
        }
        uint64_t raw = read_bits(br, w);
        int is_miss = (w > 1 && w < 64 && raw == ((1ULL << w) - 1ULL));
        double val = is_miss ? MISSING_DBL : ((double)((int64_t)raw + rf) * scale_pow10(sc));
        switch (nd->tag) {
            case TAG_XOB: c->xob = val; break;
            case TAG_YOB: c->yob = val; break;
            case TAG_DHR: c->dhr = val; break;
            case TAG_ELV: c->elv = val; break;
            case TAG_TYP: c->typ = val; break;
            case TAG_CAT: c->cat = val; break;
            case TAG_SAID: c->said = val; break;
            case TAG_QIFN: if (!is_miss) c->qifn = val; break;
            case TAG_QIFY: if (!is_miss) c->qify = val; break;
            case TAG_PRSS: c->cur_prss = val; break;
            case TAG_PMO: c->cur_pmo = val; break;
            case TAG_POB: if (c->in_pev) c->cur_pob = val; break;
            case TAG_PQM: if (c->in_pev) c->cur_pqm = val; break;
            case TAG_QOB: if (c->in_qev) c->cur_qob = val; break;
            case TAG_QQM: if (c->in_qev) c->cur_qqm = val; break;
            case TAG_TOB: if (c->in_tev) c->cur_tob = val; break;
            case TAG_TQM: if (c->in_tev) c->cur_tqm = val; break;
            case TAG_TPC: if (c->in_tev) c->cur_tpc = val; break;
            case TAG_ZOB: if (c->in_zev) c->cur_zob = val; break;
            case TAG_ZQM: if (c->in_zev) c->cur_zqm = val; break;
            case TAG_UOB: if (c->in_wev) c->cur_uob = val; break;
            case TAG_VOB: if (c->in_wev) c->cur_vob = val; break;
            case TAG_WQM: if (c->in_wev) c->cur_wqm = val; break;
            case TAG_XDR: c->lvl_xdr = val; break;
            case TAG_YDR: c->lvl_ydr = val; break;
            case TAG_HRDR: c->lvl_hrdr = val; break;
            case TAG_DDO: if (c->lvl_ddo >= MISSING_DBL * 0.5) c->lvl_ddo = val; break;
            case TAG_FFO: if (c->lvl_ffo >= MISSING_DBL * 0.5) c->lvl_ffo = val; break;
            default: break;
        }
        return;
    }
    if (nd->kind == 1) {
        if (nd->tag == TAG_SEQ_PRSLEVEL) {
            reset_level(c);
        } else if (nd->tag == TAG_SEQ_PEV) {
            c->in_pev = 1; c->cur_pob = c->cur_pqm = MISSING_DBL;
        } else if (nd->tag == TAG_SEQ_QEV) {
            c->in_qev = 1; c->cur_qob = c->cur_qqm = MISSING_DBL;
        } else if (nd->tag == TAG_SEQ_TEV) {
            c->in_tev = 1; c->cur_tob = c->cur_tqm = c->cur_tpc = MISSING_DBL;
        } else if (nd->tag == TAG_SEQ_ZEV) {
            c->in_zev = 1; c->cur_zob = c->cur_zqm = MISSING_DBL;
        } else if (nd->tag == TAG_SEQ_WEV) {
            c->in_wev = 1; c->cur_uob = c->cur_vob = c->cur_wqm = MISSING_DBL;
        }

        int i = 0;
        while (i < nd->n_children) {
            int ch = nd->children[i];
            if (nodes[ch].kind == 3) {
                uint64_t rep = read_bits(br, nodes[ch].drp_bits);
                if (i + 1 < nd->n_children) {
                    int target = nd->children[i + 1];
                    for (uint64_t r = 0; r < rep; r++) {
                        exec_prep(nodes, target, br, c);
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                exec_prep(nodes, ch, br, c);
                i += 1;
            }
        }

        if (nd->tag == TAG_SEQ_PEV) {
            if (c->pev_idx == 0) { c->lvl_pob = c->cur_pob; c->lvl_pqm = c->cur_pqm; }
            c->pev_idx++; c->in_pev = 0;
        } else if (nd->tag == TAG_SEQ_QEV) {
            if (c->qev_idx == 0) { c->lvl_qob = c->cur_qob; c->lvl_qqm = c->cur_qqm; }
            c->qev_idx++; c->in_qev = 0;
        } else if (nd->tag == TAG_SEQ_TEV) {
            if (c->tev_idx == 0) { c->lvl_tob = c->cur_tob; c->lvl_tqm = c->cur_tqm; c->lvl_tpc = c->cur_tpc; }
            if (c->lvl_tob_sens >= MISSING_DBL * 0.5 && c->cur_tob < MISSING_DBL * 0.5) {
                if (c->cur_tpc >= MISSING_DBL * 0.5 || fabs(c->cur_tpc - 8.0) > 0.5) {
                    c->lvl_tob_sens = c->cur_tob;
                    c->lvl_tqm_sens = c->cur_tqm;
                }
            }
            c->tev_idx++; c->in_tev = 0;
        } else if (nd->tag == TAG_SEQ_ZEV) {
            if (c->zev_idx == 0) { c->lvl_zob = c->cur_zob; c->lvl_zqm = c->cur_zqm; }
            c->zev_idx++; c->in_zev = 0;
        } else if (nd->tag == TAG_SEQ_WEV) {
            if (c->wev_idx == 0) { c->lvl_uob = c->cur_uob; c->lvl_vob = c->cur_vob; c->lvl_wqm = c->cur_wqm; }
            c->wev_idx++; c->in_wev = 0;
        } else if (nd->tag == TAG_SEQ_PRSLEVEL) {
            emit_prep_level(c);
        }
    }
}

#define MAX_RO_LVLS 2048
typedef struct {
    int add_w, add_s, op207;
    double tmin, tmax;
    int yr, mo, dy, hr, mn;
    double sec;
    double said, ptid, qfro, hdr_pccf;
    double lat, lon;
    int got_hdr_latlon;
    int in_roseq1, in_roseq3, in_roseq4;
    int seen_fost;
    double cur_heit, cur_arfr, cur_pccf;
    double cur_gpht, cur_pres;
    int n3;
    double r3_z[MAX_RO_LVLS];
    double r3_n[MAX_RO_LVLS];
    double r3_pccf[MAX_RO_LVLS];
    int n4;
    double r4_z[MAX_RO_LVLS];
    double r4_p[MAX_RO_LVLS];
    RoVec *out;
} RoCtx;

static double utc_to_epoch(int y, int m, int d, int H, int M, double S) {
    int yy = y - (m <= 2 ? 1 : 0);
    int era = (yy >= 0 ? yy : yy - 399) / 400;
    int yoe = yy - era * 400;
    int doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    int64_t days = (int64_t)era * 146097 + doe - 719468;
    return (double)days * 86400.0 + H * 3600.0 + M * 60.0 + S;
}

static void exec_ro(const Node *nodes, int node_idx, BitReader *br, RoCtx *c) {
    const Node *nd = &nodes[node_idx];
    if (nd->kind == 2) {
        if (nd->op_x == 1) c->add_w = (nd->op_y == 0) ? 0 : (nd->op_y - 128);
        else if (nd->op_x == 2) c->add_s = (nd->op_y == 0) ? 0 : (nd->op_y - 128);
        else if (nd->op_x == 7) c->op207 = nd->op_y;
        return;
    }
    if (nd->kind == 0) {
        if (nd->is_char) {
            char tmp[32];
            read_str(br, nd->bw / 8, tmp, sizeof(tmp));
            return;
        }
        int w = nd->bw;
        int sc = nd->scale;
        int64_t rf = nd->ref;
        if (!nd->is_code_flag) {
            w += c->add_w + (c->op207 > 0 ? ((10 * c->op207 + 2) / 3) : 0);
            sc += c->add_s + c->op207;
            if (c->op207 > 0) rf *= ipow10(c->op207);
        }
        uint64_t raw = read_bits(br, w);
        int is_miss = (w > 1 && w < 64 && raw == ((1ULL << w) - 1ULL));
        double val = is_miss ? MISSING_DBL : ((double)((int64_t)raw + rf) * scale_pow10(sc));
        switch (nd->tag) {
            case TAG_YEAR: if (!is_miss) c->yr = (int)llround(val); break;
            case TAG_MNTH: if (!is_miss) c->mo = (int)llround(val); break;
            case TAG_DAYS: if (!is_miss) c->dy = (int)llround(val); break;
            case TAG_HOUR: if (!is_miss) c->hr = (int)llround(val); break;
            case TAG_MINU: if (!is_miss) c->mn = (int)llround(val); break;
            case TAG_SECO: if (!is_miss) c->sec = val; break;
            case TAG_SAID: if (!is_miss) c->said = val; break;
            case TAG_PTID: if (!is_miss) c->ptid = val; break;
            case TAG_QFRO: if (!is_miss) c->qfro = val; break;
            case TAG_CLATH: if (!is_miss && !c->in_roseq1 && !c->got_hdr_latlon) c->lat = val; break;
            case TAG_CLONH: if (!is_miss && !c->in_roseq1 && !c->got_hdr_latlon) { c->lon = val; c->got_hdr_latlon = 1; } break;
            case TAG_FOST: c->seen_fost = 1; break;
            case TAG_HEIT: if (c->in_roseq3 && !c->seen_fost) c->cur_heit = val; break;
            case TAG_ARFR: if (c->in_roseq3 && !c->seen_fost) c->cur_arfr = val; break;
            case TAG_PCCF:
                if (c->in_roseq3) c->cur_pccf = val;
                else if (!is_miss && !c->in_roseq1 && !c->in_roseq4 && c->n3 == 0 && c->hdr_pccf >= MISSING_DBL * 0.5) c->hdr_pccf = val;
                break;
            case TAG_GPHTST: if (c->in_roseq4 && !c->seen_fost) c->cur_gpht = val; break;
            case TAG_PRES: if (c->in_roseq4 && !c->seen_fost) c->cur_pres = val; break;
            default: break;
        }
        return;
    }
    if (nd->kind == 1) {
        if (nd->tag == TAG_SEQ_ROSEQ1) c->in_roseq1 = 1;
        else if (nd->tag == TAG_SEQ_ROSEQ3) {
            c->in_roseq3 = 1; c->seen_fost = 0;
            c->cur_heit = c->cur_arfr = c->cur_pccf = MISSING_DBL;
        } else if (nd->tag == TAG_SEQ_ROSEQ4) {
            c->in_roseq4 = 1; c->seen_fost = 0;
            c->cur_gpht = c->cur_pres = MISSING_DBL;
        }

        int i = 0;
        while (i < nd->n_children) {
            int ch = nd->children[i];
            if (nodes[ch].kind == 3) {
                uint64_t rep = read_bits(br, nodes[ch].drp_bits);
                if (i + 1 < nd->n_children) {
                    int target = nd->children[i + 1];
                    for (uint64_t r = 0; r < rep; r++) {
                        exec_ro(nodes, target, br, c);
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                exec_ro(nodes, ch, br, c);
                i += 1;
            }
        }

        if (nd->tag == TAG_SEQ_ROSEQ1) c->in_roseq1 = 0;
        else if (nd->tag == TAG_SEQ_ROSEQ3) {
            if (c->cur_heit < MISSING_DBL * 0.5 && c->cur_arfr < MISSING_DBL * 0.5 && c->n3 < MAX_RO_LVLS) {
                c->r3_z[c->n3] = c->cur_heit;
                c->r3_n[c->n3] = c->cur_arfr;
                c->r3_pccf[c->n3] = c->cur_pccf;
                c->n3++;
            }
            c->in_roseq3 = 0;
        } else if (nd->tag == TAG_SEQ_ROSEQ4) {
            if (c->cur_gpht < MISSING_DBL * 0.5 && c->cur_pres < MISSING_DBL * 0.5 && c->cur_pres > 0.0 && c->n4 < MAX_RO_LVLS) {
                c->r4_z[c->n4] = c->cur_gpht;
                c->r4_p[c->n4] = c->cur_pres;
                c->n4++;
            }
            c->in_roseq4 = 0;
        }
    }
}

static double interp_logp(const double *zs, const double *ps, int n, double z) {
    if (n <= 0) return NAN;
    int best_lo = -1, best_hi = -1;
    double d_lo = 1e30, d_hi = 1e30;
    for (int i = 0; i < n; i++) {
        double dz = zs[i] - z;
        if (dz <= 0.0 && -dz < d_lo) { d_lo = -dz; best_lo = i; }
        if (dz >= 0.0 && dz < d_hi) { d_hi = dz; best_hi = i; }
    }
    if (best_lo >= 0 && best_hi >= 0) {
        if (best_lo == best_hi || fabs(zs[best_hi] - zs[best_lo]) < 1e-6) return ps[best_lo];
        double w = (z - zs[best_lo]) / (zs[best_hi] - zs[best_lo]);
        return exp((1.0 - w) * log(ps[best_lo]) + w * log(ps[best_hi]));
    }
    if (best_lo >= 0 && d_lo < 1000.0) return ps[best_lo];
    if (best_hi >= 0 && d_hi < 1000.0) return ps[best_hi];
    return NAN;
}

static int parse_msg_header(const uint8_t *msg, size_t mlen, int *out_cat, int *out_nsub,
                            int *out_a_fxy, double *out_cycle_epoch,
                            const uint8_t **out_s4, size_t *out_s4_len) {
    if (mlen < 24) return -1;
    int ed = msg[7];
    size_t off = 8;
    size_t s1_len = ((size_t)msg[off] << 16) | ((size_t)msg[off+1] << 8) | msg[off+2];
    if (off + s1_len > mlen) return -1;
    const uint8_t *s1 = msg + off;
    int has_s2, cat, yr, mo, dy, hr, mn;
    if (ed == 3) {
        has_s2 = (s1[7] & 0x80) != 0;
        cat = s1[8];
        yr = s1[12];
        yr = (yr < 80) ? (2000 + yr) : (1900 + yr);
        mo = s1[13]; dy = s1[14]; hr = s1[15]; mn = s1[16];
    } else {
        has_s2 = (s1[9] & 0x80) != 0;
        cat = s1[10];
        yr = ((int)s1[15] << 8) | s1[16];
        mo = s1[17]; dy = s1[18]; hr = s1[19]; mn = s1[20];
    }
    off += s1_len;
    if (has_s2) {
        if (off + 3 > mlen) return -1;
        size_t s2_len = ((size_t)msg[off] << 16) | ((size_t)msg[off+1] << 8) | msg[off+2];
        off += s2_len;
    }
    if (off + 9 > mlen) return -1;
    size_t s3_len = ((size_t)msg[off] << 16) | ((size_t)msg[off+1] << 8) | msg[off+2];
    if (off + s3_len > mlen) return -1;
    const uint8_t *s3 = msg + off;
    int nsub = ((int)s3[4] << 8) | s3[5];
    int ndesc = (int)(s3_len - 7) / 2;
    int a_fxy = 0;
    if (ndesc >= 2) {
        int w = ((int)s3[9] << 8) | s3[10];
        int f = (w >> 14) & 3, x = (w >> 8) & 0x3F, y = w & 0xFF;
        a_fxy = f * 100000 + x * 1000 + y;
    }
    off += s3_len;
    if (off + 4 > mlen) return -1;
    size_t s4_len = ((size_t)msg[off] << 16) | ((size_t)msg[off+1] << 8) | msg[off+2];
    if (off + s4_len > mlen || s4_len < 4) return -1;
    *out_cat = cat;
    *out_nsub = nsub;
    *out_a_fxy = a_fxy;
    *out_cycle_epoch = utc_to_epoch(yr, mo, dy, hr, mn, 0.0);
    *out_s4 = msg + off + 4;
    *out_s4_len = s4_len - 4;
    return 0;
}

int decode_prepbufr_file(
    const char *path,
    const Node *nodes,
    int n_nodes,
    const int *wanted_fxy,
    const int *wanted_fam,
    int n_wanted,
    double tmin,
    double tmax,
    PrepRec **out_recs,
    size_t *out_count,
    int *out_subsets_decoded,
    int *out_align_mismatches
) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    size_t fsz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(fp); return -2; }
    if (fread(buf, 1, fsz, fp) != fsz) { free(buf); fclose(fp); return -3; }
    fclose(fp);

    PrepVec vec = {NULL, 0, 0};
    int subsets_ok = 0;
    int align_bad = 0;
    g_satwnd_low_confidence = 0;

    size_t pos = 0;
    size_t mlen = 0;
    int more;
    while ((more = next_message(buf, fsz, &pos, &mlen)) != 0) {
        if (more < 0) { free(buf); free(vec.data); return FILE_CUT_SHORT; }
        int cat, nsub, a_fxy;
        double cyc_epoch;
        const uint8_t *s4;
        size_t s4_len;
        if (parse_msg_header(buf + pos, mlen, &cat, &nsub, &a_fxy, &cyc_epoch, &s4, &s4_len) == 0) {
            if (cat != 11 && nsub > 0) {
                int fam = -1;
                for (int k = 0; k < n_wanted; k++) {
                    if (wanted_fxy[k] == a_fxy) { fam = wanted_fam[k]; break; }
                }
                if (fam >= 0) {
                    int root_idx = -1;
                    for (int ni = 0; ni < n_nodes; ni++) {
                        if (nodes[ni].kind == 1 && nodes[ni].fxy == a_fxy) { root_idx = ni; break; }
                    }
                    if (root_idx >= 0) {
                        BitReader br = {s4, s4_len, 0};
                        for (int s = 0; s < nsub; s++) {
                            size_t sub_start_bit = br.bitpos;
                            uint64_t bytcnt = read_bits(&br, 16);
                            size_t next_sub_bit = sub_start_bit + (size_t)bytcnt * 8;
                            if (next_sub_bit > s4_len * 8 || bytcnt < 2) break;

                            PrepCtx ctx;
                            memset(&ctx, 0, sizeof(ctx));
                            ctx.fam = fam;
                            ctx.cycle_epoch = cyc_epoch;
                            ctx.tmin = tmin;
                            ctx.tmax = tmax;
                            ctx.xob = ctx.yob = ctx.dhr = ctx.elv = ctx.typ = ctx.said = MISSING_DBL;
                            ctx.out = &vec;
                            reset_level(&ctx);
                            ctx.qifn = ctx.qify = MISSING_DBL;

                            size_t rows_before = vec.len;
                            exec_prep(nodes, root_idx, &br, &ctx);

                            // The dictionaries up to 2014 keep a surface report in PRSLEVEL, which has written it already.
                            if (fam == 2 && vec.len == rows_before) {
                                emit_prep_level(&ctx);
                            }
                            if (fam == 3) {   // the confidence stands after the wind: take the wind out again
                                double conf = (ctx.qify < MISSING_DBL * 0.5) ? ctx.qify : ctx.qifn;
                                if (conf < MISSING_DBL * 0.5 && conf < satwnd_min_confidence(ctx.typ)) {
                                    g_satwnd_low_confidence += (int)(vec.len - rows_before);
                                    vec.len = rows_before;
                                }
                            }

                            // NCEP's writer counts 9 to 16 bits more than the data. Anything else means the dictionary
                            // does not fit this report: none of its values is kept. (A report too long to count is alone.)
                            size_t used = br.bitpos - sub_start_bit;
                            if (!(nsub == 1 && used > 65530 * 8) && (br.bitpos > next_sub_bit || br.bitpos + 16 < next_sub_bit)) {
                                align_bad++;
                                vec.len = rows_before;
                            }
                            br.bitpos = next_sub_bit;
                            subsets_ok++;
                        }
                    }
                }
            }
        }
        pos += mlen;
    }

    free(buf);
    *out_recs = vec.data;
    *out_count = vec.len;
    *out_subsets_decoded = subsets_ok;
    *out_align_mismatches = align_bad;
    return 0;
}

int decode_gpsro_file(
    const char *path,
    const Node *nodes,
    int n_nodes,
    int target_fxy,
    double tmin,
    double tmax,
    RoRec **out_recs,
    size_t *out_count,
    int *out_profiles_kept,
    int *out_align_mismatches,
    int *out_profiles_bad
) {
    *out_profiles_bad = 0;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    size_t fsz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(fp); return -2; }
    if (fread(buf, 1, fsz, fp) != fsz) { free(buf); fclose(fp); return -3; }
    fclose(fp);

    int root_idx = -1;
    for (int ni = 0; ni < n_nodes; ni++) {
        if (nodes[ni].kind == 1 && nodes[ni].fxy == target_fxy) { root_idx = ni; break; }
    }
    if (root_idx < 0) { free(buf); return -4; }

    RoVec vec = {NULL, 0, 0};
    int profs_kept = 0;
    int align_bad = 0;
    int prof_seq = 0;

    size_t pos = 0;
    size_t mlen = 0;
    int more;
    while ((more = next_message(buf, fsz, &pos, &mlen)) != 0) {
        if (more < 0) { free(buf); free(vec.data); return FILE_CUT_SHORT; }
        int cat, nsub, a_fxy;
        double cyc_epoch;
        const uint8_t *s4;
        size_t s4_len;
        if (parse_msg_header(buf + pos, mlen, &cat, &nsub, &a_fxy, &cyc_epoch, &s4, &s4_len) == 0) {
            if (cat != 11 && nsub > 0 && a_fxy == target_fxy) {
                BitReader br = {s4, s4_len, 0};
                for (int s = 0; s < nsub; s++) {
                    size_t sub_start_bit = br.bitpos;
                    uint64_t bytcnt = read_bits(&br, 16);
                    size_t next_sub_bit = sub_start_bit + (size_t)bytcnt * 8;
                    if (next_sub_bit > s4_len * 8 || bytcnt < 2) break;

                    RoCtx ctx;
                    memset(&ctx, 0, sizeof(ctx));
                    ctx.tmin = tmin; ctx.tmax = tmax;
                    ctx.lat = ctx.lon = ctx.said = ctx.ptid = ctx.qfro = ctx.hdr_pccf = MISSING_DBL;
                    ctx.out = &vec;
                    exec_ro(nodes, root_idx, &br, &ctx);

                    if (br.bitpos > next_sub_bit + 16) align_bad++;
                    br.bitpos = next_sub_bit;

                    if (ctx.yr >= 2000 && ctx.yr <= 2100 && ctx.mo >= 1 && ctx.mo <= 12 &&
                        ctx.dy >= 1 && ctx.dy <= 31 && ctx.got_hdr_latlon && ctx.n3 > 0) {
                        double ep = utc_to_epoch(ctx.yr, ctx.mo, ctx.dy, ctx.hr, ctx.mn, ctx.sec);
                        // the centre's own marks: percent confidence 0, or QFRO bit 6 (refractivity not nominal)
                        int marked_bad = ctx.hdr_pccf == 0.0 || (ctx.qfro < MISSING_DBL * 0.5 && ((int)llround(ctx.qfro) & (1 << 10)));
                        if (marked_bad) (*out_profiles_bad)++;
                        if (!marked_bad && ep >= tmin && ep <= tmax && ctx.lat >= -90.0 && ctx.lat <= 90.0) {
                            double lon = ctx.lon;
                            while (lon > 180.0) lon -= 360.0;
                            while (lon < -180.0) lon += 360.0;
                            char pid[24];
                            int sid_i = (ctx.said < MISSING_DBL * 0.5) ? (int)llround(ctx.said) : 0;
                            prof_seq++;
                            snprintf(pid, sizeof(pid), "RO%03d_%02d%02d%02d_%04d",
                                     sid_i, ctx.hr, ctx.mn, (int)ctx.sec, prof_seq % 10000);
                            int emitted = 0;
                            double last_z = -1e9;
                            for (int i = 0; i < ctx.n3; i++) {
                                double z = ctx.r3_z[i];
                                double N = ctx.r3_n[i];
                                if (z < 200.0 || z > 35000.0) continue;
                                if (N <= 0.01 || N > 500.0) continue;
                                if (fabs(z - last_z) < 400.0) continue;
                                double p_pa = interp_logp(ctx.r4_z, ctx.r4_p, ctx.n4, z);
                                if (!isfinite(p_pa) || p_pa < 50.0 || p_pa > 110000.0) {
                                    p_pa = 101325.0 * exp(-z / 7200.0);
                                }
                                RoRec r;
                                r.lat = ctx.lat;
                                r.lon = lon;
                                r.z_m = z;
                                r.p_pa = p_pa;
                                r.N_obs = N;
                                r.epoch = ep;
                                strncpy(r.station, pid, sizeof(r.station) - 1);
                                r.station[sizeof(r.station) - 1] = '\0';
                                ro_push(&vec, &r);
                                last_z = z;
                                emitted++;
                            }
                            if (emitted > 0) profs_kept++;
                        }
                    }
                }
            }
        }
        pos += mlen;
    }

    free(buf);
    *out_recs = vec.data;
    *out_count = vec.len;
    *out_profiles_kept = profs_kept;
    *out_align_mismatches = align_bad;
    return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// NCEP aircraft dump BUFR (gdas.aircar / gdas.aircft, NC004xxx): one flight level a report, raw values with the
// dump's own quality marks (no prepBUFR events). The non-restricted prepBUFR (.nr) carries no AIRCAR (MDCRS
// ACARS) message at all; these dumps do (NCAR ds351.0).
// ---------------------------------------------------------------------------------------------------------------
typedef struct {
    int add_w, add_s, op207;
    int yr, mo, dy, hr, mn;
    double sec;
    double lat, lon, prlc, alt, tmdb, qmat, wdir, wspd, qmwn;
    char acid[16], acrn[16];
} AcCtx;

static void exec_ac(const Node *nodes, int node_idx, BitReader *br, AcCtx *c) {
    const Node *nd = &nodes[node_idx];
    if (nd->kind == 2) {
        if (nd->op_x == 1) c->add_w = (nd->op_y == 0) ? 0 : (nd->op_y - 128);
        else if (nd->op_x == 2) c->add_s = (nd->op_y == 0) ? 0 : (nd->op_y - 128);
        else if (nd->op_x == 7) c->op207 = nd->op_y;
        return;
    }
    if (nd->kind == 0) {
        if (nd->is_char) {
            char tmp[32];
            read_str(br, nd->bw / 8, tmp, sizeof(tmp));
            if (nd->tag == TAG_ACID && c->acid[0] == '\0') { strncpy(c->acid, tmp, 15); c->acid[15] = '\0'; }
            else if (nd->tag == TAG_ACRN && c->acrn[0] == '\0') { strncpy(c->acrn, tmp, 15); c->acrn[15] = '\0'; }
            return;
        }
        int w = nd->bw;
        int sc = nd->scale;
        int64_t rf = nd->ref;
        if (!nd->is_code_flag) {
            w += c->add_w + (c->op207 > 0 ? ((10 * c->op207 + 2) / 3) : 0);
            sc += c->add_s + c->op207;
            if (c->op207 > 0) rf *= ipow10(c->op207);
        }
        uint64_t raw = read_bits(br, w);
        int is_miss = (w > 1 && w < 64 && raw == ((1ULL << w) - 1ULL));
        if (is_miss) return;
        double val = (double)((int64_t)raw + rf) * scale_pow10(sc);
        // the first value of each element is the report's (later ones belong to nested sequences)
        switch (nd->tag) {
            case TAG_YEAR: if (c->yr < 0) c->yr = (int)llround(val); break;
            case TAG_MNTH: if (c->mo < 0) c->mo = (int)llround(val); break;
            case TAG_DAYS: if (c->dy < 0) c->dy = (int)llround(val); break;
            case TAG_HOUR: if (c->hr < 0) c->hr = (int)llround(val); break;
            case TAG_MINU: if (c->mn < 0) c->mn = (int)llround(val); break;
            case TAG_SECO: if (c->sec >= MISSING_DBL * 0.5) c->sec = val; break;
            case TAG_CLAT: case TAG_CLATH: if (c->lat >= MISSING_DBL * 0.5) c->lat = val; break;
            case TAG_CLON: case TAG_CLONH: if (c->lon >= MISSING_DBL * 0.5) c->lon = val; break;
            case TAG_PRLC: if (c->prlc >= MISSING_DBL * 0.5) c->prlc = val; break;
            case TAG_FLVL: case TAG_PSAL: case TAG_HMSL: case TAG_FLVLST: case TAG_IALT:
                if (c->alt >= MISSING_DBL * 0.5) c->alt = val; break;
            case TAG_TMDB: if (c->tmdb >= MISSING_DBL * 0.5) c->tmdb = val; break;
            case TAG_QMAT: if (c->qmat >= MISSING_DBL * 0.5) c->qmat = val; break;
            case TAG_WDIR: if (c->wdir >= MISSING_DBL * 0.5) c->wdir = val; break;
            case TAG_WSPD: if (c->wspd >= MISSING_DBL * 0.5) c->wspd = val; break;
            case TAG_QMWN: if (c->qmwn >= MISSING_DBL * 0.5) c->qmwn = val; break;
            default: break;
        }
        return;
    }
    if (nd->kind == 1) {
        int i = 0;
        while (i < nd->n_children) {
            int ch = nd->children[i];
            if (nodes[ch].kind == 3) {
                uint64_t rep = read_bits(br, nodes[ch].drp_bits);
                if (i + 1 < nd->n_children) {
                    int target = nd->children[i + 1];
                    for (uint64_t r = 0; r < rep; r++) exec_ac(nodes, target, br, c);
                    i += 2;
                } else {
                    i += 1;
                }
            } else {
                exec_ac(nodes, ch, br, c);
                i += 1;
            }
        }
    }
}

// Pressure (Pa) at a pressure altitude (m), ICAO standard atmosphere: flight levels (FLVL, PSAL, FLVLST, the AMDAR
// HMSL) and the MDCRS ACARS indicated altitude (IALT) are pressure altitudes; a reported pressure (PRLC) is used first.
double std_atm_pressure(double h) {
    if (h <= 11000.0) return 101325.0 * pow(1.0 - 2.25577e-5 * h, 5.25588);
    if (h <= 20000.0) return 22632.06 * exp(-1.576885e-4 * (h - 11000.0));
    return 5474.889 * pow(1.0 + 4.61574e-6 * (h - 20000.0), -34.16319);
}

// Quality marks of the dump (code tables 033193/033195): 0-3 kept, the same rule as the prepBUFR marks above;
// a missing mark is kept.
#define AC_QM_MAX 3.0

int decode_aircraft_dump_file(
    const char *path,
    const Node *nodes,
    int n_nodes,
    const int *wanted_fxy,
    int n_wanted,
    double tmin,
    double tmax,
    PrepRec **out_recs,
    size_t *out_count,
    int *out_subsets,      // per wanted type: reports in the file
    int *out_in_window,    // per wanted type: reports inside [tmin, tmax] with a position
    int *out_kept,         // per wanted type: reports kept (pressure and a usable temperature or wind)
    int *out_drop,         // [0] no pressure, [1] neither temperature nor wind usable
    int *out_qm_hist,      // in-window reports by quality mark: [0..15] temperature, [16..31] wind; 15 = missing
    int *out_align_mismatches
) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    size_t fsz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { fclose(fp); return -2; }
    if (fread(buf, 1, fsz, fp) != fsz) { free(buf); fclose(fp); return -3; }
    fclose(fp);

    PrepVec vec = {NULL, 0, 0};
    int align_bad = 0;
    size_t pos = 0;
    size_t mlen = 0;
    int more;
    while ((more = next_message(buf, fsz, &pos, &mlen)) != 0) {
        if (more < 0) { free(buf); free(vec.data); return FILE_CUT_SHORT; }
        int cat, nsub, a_fxy;
        double cyc_epoch;
        const uint8_t *s4;
        size_t s4_len;
        if (parse_msg_header(buf + pos, mlen, &cat, &nsub, &a_fxy, &cyc_epoch, &s4, &s4_len) == 0
                && cat != 11 && nsub > 0) {
            int ti = -1;
            for (int k = 0; k < n_wanted; k++) if (wanted_fxy[k] == a_fxy) { ti = k; break; }
            int root_idx = -1;
            if (ti >= 0) {
                for (int ni = 0; ni < n_nodes; ni++) {
                    if (nodes[ni].kind == 1 && nodes[ni].fxy == a_fxy) { root_idx = ni; break; }
                }
            }
            if (root_idx >= 0) {
                BitReader br = {s4, s4_len, 0};
                for (int s = 0; s < nsub; s++) {
                    size_t sub_start_bit = br.bitpos;
                    uint64_t bytcnt = read_bits(&br, 16);
                    size_t next_sub_bit = sub_start_bit + (size_t)bytcnt * 8;
                    if (next_sub_bit > s4_len * 8 || bytcnt < 2) break;
                    AcCtx c;
                    memset(&c, 0, sizeof(c));
                    c.yr = c.mo = c.dy = c.hr = c.mn = -1;
                    c.sec = c.lat = c.lon = c.prlc = c.alt = c.tmdb = c.qmat = MISSING_DBL;
                    c.wdir = c.wspd = c.qmwn = MISSING_DBL;
                    exec_ac(nodes, root_idx, &br, &c);
                    if (br.bitpos > next_sub_bit + 16) align_bad++;
                    br.bitpos = next_sub_bit;
                    out_subsets[ti]++;

                    if (c.yr < 1900 || c.mo < 1 || c.mo > 12 || c.dy < 1 || c.dy > 31 || c.hr < 0 || c.mn < 0) continue;
                    double sec = (c.sec < MISSING_DBL * 0.5) ? c.sec : 0.0;
                    double ep = utc_to_epoch(c.yr, c.mo, c.dy, c.hr, c.mn, sec);
                    if (ep < tmin || ep > tmax) continue;
                    if (c.lat >= MISSING_DBL * 0.5 || c.lon >= MISSING_DBL * 0.5 || c.lat < -90.0 || c.lat > 90.0) continue;
                    out_in_window[ti]++;
                    out_qm_hist[(c.qmat >= MISSING_DBL * 0.5) ? 15 : (c.qmat < 0 ? 14 : (c.qmat > 14 ? 14 : (int)c.qmat))]++;
                    out_qm_hist[16 + ((c.qmwn >= MISSING_DBL * 0.5) ? 15 : (c.qmwn < 0 ? 14 : (c.qmwn > 14 ? 14 : (int)c.qmwn)))]++;

                    double p_pa = NAN;
                    if (c.prlc < MISSING_DBL * 0.5 && c.prlc >= 10000.0 && c.prlc <= 105000.0) p_pa = c.prlc;
                    else if (c.alt < MISSING_DBL * 0.5 && c.alt >= -500.0 && c.alt <= 20000.0) p_pa = std_atm_pressure(c.alt);
                    if (!isfinite(p_pa) || p_pa < 10000.0 || p_pa > 105000.0) { out_drop[0]++; continue; }

                    double T_k = NAN;
                    if (c.tmdb < MISSING_DBL * 0.5 && (c.qmat >= MISSING_DBL * 0.5 || c.qmat <= AC_QM_MAX)
                            && c.tmdb >= 170.0 && c.tmdb <= 340.0) T_k = c.tmdb;
                    double u = NAN, v = NAN;
                    if (c.wdir < MISSING_DBL * 0.5 && c.wspd < MISSING_DBL * 0.5
                            && (c.qmwn >= MISSING_DBL * 0.5 || c.qmwn <= AC_QM_MAX)
                            && c.wdir >= 0.0 && c.wdir <= 360.0 && c.wspd >= 0.0 && c.wspd <= 160.0
                            && !(c.wdir == 0.0 && c.wspd > 0.0)) {   // WMO 0 11 001: direction 0 is calm
                        double rad = c.wdir * M_PI / 180.0;
                        u = -c.wspd * sin(rad);
                        v = -c.wspd * cos(rad);
                    }
                    if (!isfinite(T_k) && !isfinite(u)) { out_drop[1]++; continue; }

                    double lon = c.lon;
                    while (lon > 180.0) lon -= 360.0;
                    while (lon < -180.0) lon += 360.0;
                    PrepRec rec;
                    memset(&rec, 0, sizeof(rec));
                    rec.fam = 1;
                    rec.lat = c.lat;
                    rec.lon = lon;
                    rec.p_pa = p_pa;
                    rec.z_m = NAN;
                    rec.elev_m = NAN;
                    rec.T_k = T_k;
                    rec.qv = NAN;
                    rec.u = u;
                    rec.v = v;
                    rec.epoch = ep;
                    const char *st = c.acrn[0] ? c.acrn : c.acid;
                    if (st[0] == '\0') {
                        snprintf(rec.station, sizeof(rec.station), "S1_%04d",
                                 (int)(fabs(c.lat * 10.0) * 100.0 + fabs(lon * 10.0)) % 9999);
                    } else {
                        strncpy(rec.station, st, sizeof(rec.station) - 1);
                        rec.station[sizeof(rec.station) - 1] = '\0';
                    }
                    prep_push(&vec, &rec);
                    out_kept[ti]++;
                }
            }
        }
        pos += mlen;
    }
    free(buf);
    *out_recs = vec.data;
    *out_count = vec.len;
    *out_align_mismatches = align_bad;
    return 0;
}

void free_buf(void *p) { free(p); }
"""

TAG = {
    "NONE": 0,
    "SID": 1, "XOB": 2, "YOB": 3, "DHR": 4, "ELV": 5, "TYP": 6, "CAT": 7, "SAID": 8, "ACID": 9,
    "POB": 10, "PQM": 11, "QOB": 12, "QQM": 13, "TOB": 14, "TQM": 15, "TPC": 16,
    "ZOB": 17, "ZQM": 18, "UOB": 19, "VOB": 20, "WQM": 21, "PRSS": 22, "PMO": 23,
    "SEQ_PRSLEVEL": 24, "SEQ_PEV": 25, "SEQ_QEV": 26, "SEQ_TEV": 27, "SEQ_ZEV": 28, "SEQ_WEV": 29,
    "YEAR": 30, "MNTH": 31, "DAYS": 32, "HOUR": 33, "MINU": 34, "SECO": 35,
    "CLATH": 36, "CLONH": 37, "HEIT": 38, "ARFR": 39, "GPHTST": 40, "PRES": 41,
    "FOST": 42, "PTID": 43, "QFRO": 44, "PCCF": 45,
    "SEQ_ROSEQ1": 46, "SEQ_ROSEQ3": 47, "SEQ_ROSEQ4": 48,
    "PRLC": 49, "FLVL": 50, "PSAL": 51, "HMSL": 52, "FLVLST": 53, "TMDB": 54, "QMAT": 55,
    "WDIR": 56, "WSPD": 57, "QMWN": 58, "CLAT": 59, "CLON": 60, "ACRN": 61, "IALT": 62,
    "DDO": 63, "FFO": 64, "QIFN": 65, "QIFY": 66, "XDR": 67, "YDR": 68, "HRDR": 69,
}


#: The helper's code for a file that ends inside a message.
FILE_CUT_SHORT = -9

#: Families of ``decode_prepbufr``: the four kinds of report, and what NOAA refused of aircraft and surface reports.
PREP_FAMILIES = (0, 1, 2, 3)
AIRCRAFT_REFUSED, SURFACE_REFUSED = 11, 12


class CNode(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int),
        ("fxy", ctypes.c_int),
        ("scale", ctypes.c_int),
        ("ref", ctypes.c_int64),
        ("bw", ctypes.c_int),
        ("is_char", ctypes.c_int),
        ("is_code_flag", ctypes.c_int),
        ("tag", ctypes.c_int),
        ("drp_bits", ctypes.c_int),
        ("op_x", ctypes.c_int),
        ("op_y", ctypes.c_int),
        ("n_children", ctypes.c_int),
        ("children", ctypes.c_int * 64),
    ]


class CPrepRec(ctypes.Structure):
    _fields_ = [
        ("fam", ctypes.c_int32),
        ("lat", ctypes.c_double),
        ("lon", ctypes.c_double),
        ("p_pa", ctypes.c_double),
        ("z_m", ctypes.c_double),
        ("elev_m", ctypes.c_double),
        ("T_k", ctypes.c_double),
        ("qv", ctypes.c_double),
        ("u", ctypes.c_double),
        ("v", ctypes.c_double),
        ("epoch", ctypes.c_double),
        ("station", ctypes.c_char * 16),
    ]


class CRoRec(ctypes.Structure):
    _fields_ = [
        ("lat", ctypes.c_double),
        ("lon", ctypes.c_double),
        ("z_m", ctypes.c_double),
        ("p_pa", ctypes.c_double),
        ("N_obs", ctypes.c_double),
        ("epoch", ctypes.c_double),
        ("station", ctypes.c_char * 24),
    ]


def _compile_helper() -> ctypes.CDLL:
    src_hash = hashlib.sha256(_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"woof_gda_dxbufr_{src_hash}.so"
    if not so_path.is_file():
        c_path = so_path.with_suffix(".c")
        c_path.write_text(_C_SOURCE, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.decode_prepbufr_file.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(CNode), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.POINTER(CPrepRec)), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.decode_prepbufr_file.restype = ctypes.c_int
    lib.decode_gpsro_file.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(CNode), ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.POINTER(CRoRec)), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.decode_gpsro_file.restype = ctypes.c_int
    lib.decode_aircraft_dump_file.argtypes = [
        ctypes.c_char_p, ctypes.POINTER(CNode), ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.POINTER(CPrepRec)), ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.decode_aircraft_dump_file.restype = ctypes.c_int
    lib.std_atm_pressure.argtypes = [ctypes.c_double]
    lib.std_atm_pressure.restype = ctypes.c_double
    lib.free_buf.argtypes = [ctypes.c_void_p]
    lib.free_buf.restype = None
    return lib


def _check_read(path: Path, rc: int) -> None:
    """Stop on a file a reader of the helper did not finish. A file cut short gave the reports before the cut and no word
    of the rest: half a GDAS prepBUFR holds no surface station."""
    if rc == FILE_CUT_SHORT:
        raise RuntimeError(f"{path} is cut short: it ends inside a message after {Path(path).stat().st_size} bytes. "
                           "Download it again.")
    if rc != 0:
        raise RuntimeError(f"{path} could not be read (code {rc})")


def extract_dx_tables(path: Path) -> tuple[dict[str, int], dict[str, tuple], dict[str, tuple]]:
    """Extract embedded NCEP DX Table A, B, D from the leading cat=11 BUFR messages."""
    tab_a_by_mnem: dict[str, int] = {}
    tab_b: dict[str, tuple] = {}
    tab_d: dict[str, tuple] = {}
    with open(path, "rb") as f:
        while True:
            bid = eccodes.codes_bufr_new_from_file(f)
            if bid is None:
                break
            cat = eccodes.codes_get(bid, "dataCategory")
            nsub = eccodes.codes_get(bid, "numberOfSubsets")
            if cat != 11:
                eccodes.codes_release(bid)
                break
            if nsub == 0:
                eccodes.codes_release(bid)
                continue
            eccodes.codes_set(bid, "unpack", 1)
            try:
                for c, l1 in zip(
                    eccodes.codes_get_array(bid, "tableAEntry"),
                    eccodes.codes_get_array(bid, "tableALine1"),
                ):
                    mnem = str(l1)[:8].strip()
                    tab_a_by_mnem[mnem] = int(str(c).strip())
            except Exception:
                pass
            try:
                for f_, x_, y_, e1, u_, s1, s2, r1, r2, w_ in zip(
                    eccodes.codes_get_array(bid, "fDescriptorToBeAddedOrDefined"),
                    eccodes.codes_get_array(bid, "xDescriptorToBeAddedOrDefined"),
                    eccodes.codes_get_array(bid, "yDescriptorToBeAddedOrDefined"),
                    eccodes.codes_get_array(bid, "elementNameLine1"),
                    eccodes.codes_get_array(bid, "unitsName"),
                    eccodes.codes_get_array(bid, "unitsScaleSign"),
                    eccodes.codes_get_array(bid, "unitsScale"),
                    eccodes.codes_get_array(bid, "unitsReferenceSign"),
                    eccodes.codes_get_array(bid, "unitsReferenceValue"),
                    eccodes.codes_get_array(bid, "elementDataWidth"),
                ):
                    if str(f_).strip() == "0":
                        fxy = f"0{int(x_):02d}{int(y_):03d}"
                        sc = int(str(s2).strip() or "0") * (-1 if str(s1).strip() == "-" else 1)
                        rf = int(str(r2).strip() or "0") * (-1 if str(r1).strip() == "-" else 1)
                        tab_b[fxy] = (str(e1)[:8].strip(), sc, rf, int(str(w_).strip() or "0"), str(u_).strip())
            except Exception:
                pass

            it = eccodes.codes_bufr_keys_iterator_new(bid)
            cur_f = cur_x = cur_y = cur_name = None
            cur_seq: list[str] = []
            in_d = False
            while eccodes.codes_bufr_keys_iterator_next(it):
                k = eccodes.codes_bufr_keys_iterator_get_name(it)
                if not k.startswith("#"):
                    continue
                base = k.split("#", 2)[2]
                if base == "fDescriptorToBeAddedOrDefined":
                    v = str(eccodes.codes_get(bid, k)).strip()
                    if cur_f == "3" and cur_seq and cur_x is not None:
                        tab_d[f"3{int(cur_x):02d}{int(cur_y):03d}"] = (cur_name, list(cur_seq))
                    if v == "3":
                        cur_f = "3"; cur_x = cur_y = None; cur_name = ""; cur_seq = []; in_d = True
                    else:
                        in_d = False; cur_f = None
                elif in_d:
                    if base == "xDescriptorToBeAddedOrDefined":
                        cur_x = str(eccodes.codes_get(bid, k)).strip()
                    elif base == "yDescriptorToBeAddedOrDefined":
                        cur_y = str(eccodes.codes_get(bid, k)).strip()
                    elif base in ("elementNameLine1", "text") and not cur_name:
                        cur_name = str(eccodes.codes_get(bid, k)).strip()[:8].strip()
                    elif base == "descriptorDefiningSequence":
                        cur_seq.append(str(eccodes.codes_get(bid, k)).strip())
            if cur_f == "3" and cur_seq and cur_x is not None:
                tab_d[f"3{int(cur_x):02d}{int(cur_y):03d}"] = (cur_name, list(cur_seq))
            eccodes.codes_bufr_keys_iterator_delete(it)
            eccodes.codes_release(bid)
    return tab_a_by_mnem, tab_b, tab_d


def build_c_nodes(tab_b: dict[str, tuple], tab_d: dict[str, tuple]) -> tuple[ctypes.Array, dict[str, int]]:
    """Compile DX Table B/D into a flat CNode graph for the C bitstream interpreter."""
    fxy_to_idx: dict[str, int] = {}
    node_list: list[CNode] = []

    def get_or_add(fxy_str: str) -> int:
        if fxy_str in fxy_to_idx:
            return fxy_to_idx[fxy_str]
        idx = len(node_list)
        fxy_to_idx[fxy_str] = idx
        nd = CNode()
        nd.fxy = int(fxy_str)
        node_list.append(nd)

        if fxy_str.startswith("2"):
            nd.kind = 2
            nd.op_x = int(fxy_str[1:3])
            nd.op_y = int(fxy_str[3:6])
        elif fxy_str in ("360001", "360002", "360003", "360004"):
            nd.kind = 3
            nd.drp_bits = {"360001": 16, "360002": 8, "360003": 8, "360004": 1}[fxy_str]
        elif fxy_str in tab_b:
            mnem, sc, rf, bw, units = tab_b[fxy_str]
            nd.kind = 0
            nd.scale = sc
            nd.ref = rf
            nd.bw = bw
            nd.is_char = 1 if "IA5" in units.upper() else 0
            nd.is_code_flag = 1 if ("CODE" in units.upper() or "FLAG" in units.upper()) else 0
            nd.tag = TAG.get(mnem, 0)
        elif fxy_str in tab_d:
            mnem, seq = tab_d[fxy_str]
            nd.kind = 1
            if mnem in ("PRSLEVEL", "PRSLEVLA"):
                nd.tag = TAG["SEQ_PRSLEVEL"]
            elif mnem == "P__EVENT":
                nd.tag = TAG["SEQ_PEV"]
            elif mnem == "Q__EVENT":
                nd.tag = TAG["SEQ_QEV"]
            elif mnem == "T__EVENT":
                nd.tag = TAG["SEQ_TEV"]
            elif mnem == "Z__EVENT":
                nd.tag = TAG["SEQ_ZEV"]
            elif mnem == "W__EVENT":
                nd.tag = TAG["SEQ_WEV"]
            elif mnem == "ROSEQ1":
                nd.tag = TAG["SEQ_ROSEQ1"]
            elif mnem == "ROSEQ3":
                nd.tag = TAG["SEQ_ROSEQ3"]
            elif mnem == "ROSEQ4":
                nd.tag = TAG["SEQ_ROSEQ4"]
            child_ids = [get_or_add(ch) for ch in seq]
            nd.n_children = len(child_ids)
            for ci, cid in enumerate(child_ids):
                nd.children[ci] = cid
        else:
            nd.kind = 2
            nd.op_x = 0
            nd.op_y = 0
        return idx

    for fxy in tab_b:
        get_or_add(fxy)
    for fxy in tab_d:
        get_or_add(fxy)

    arr = (CNode * len(node_list))(*node_list)
    return arr, fxy_to_idx


def assign_disjoint_split(family: str, stations: np.ndarray, withheld_pct: int = 25) -> np.ndarray:
    """Deterministic station/profile-ID-disjoint holdout (guaranteed overlap == 0)."""
    uniq = np.unique(stations)
    withheld_set = set()
    for s in uniq:
        h = int(hashlib.sha256(f"{family}:{s}".encode("utf-8")).hexdigest()[:8], 16)
        if (h % 100) < withheld_pct:
            withheld_set.add(s)
    mask = np.array([s in withheld_set for s in stations], dtype=bool)
    train_st = set(stations[~mask].tolist())
    with_st = set(stations[mask].tolist())
    assert len(train_st & with_st) == 0, f"Leakage in {family}: overlap={len(train_st & with_st)}"
    return mask


def classify_region(lat: np.ndarray, lon: np.ndarray) -> dict[str, int]:
    """Coarse continental / oceanic breakdown for manifest diagnostics."""
    counts = {
        "North_America": 0,
        "South_America": 0,
        "Europe": 0,
        "Africa": 0,
        "Asia": 0,
        "Oceania_Australia": 0,
        "Antarctica": 0,
        "Global_Oceans_Other": 0,
    }
    for la, lo in zip(lat, lon):
        if la <= -60.0:
            counts["Antarctica"] += 1
        elif 15.0 <= la <= 75.0 and -170.0 <= lo <= -50.0:
            counts["North_America"] += 1
        elif -60.0 < la < 15.0 and -90.0 <= lo <= -30.0:
            counts["South_America"] += 1
        elif 35.0 <= la <= 72.0 and -12.0 <= lo <= 42.0:
            counts["Europe"] += 1
        elif -36.0 <= la < 35.0 and -20.0 <= lo <= 52.0:
            counts["Africa"] += 1
        elif 5.0 <= la <= 78.0 and 42.0 < lo <= 180.0:
            counts["Asia"] += 1
        elif -50.0 <= la <= 5.0 and 105.0 <= lo <= 180.0:
            counts["Oceania_Australia"] += 1
        else:
            counts["Global_Oceans_Other"] += 1
    return counts


#: Columns of NDBC's latest_obs.txt, as its own first line names them.
NDBC_COLUMNS = "STN LAT LON YYYY MM DD hh mm WDIR WSPD GST WVHT DPD APD MWD PRES PTDY ATMP WTMP DEWP VIS TIDE".split()


def parse_ndbc_latest(path: Path, tmin: float, tmax: float) -> list[dict[str, Any]]:
    """Parse free NDBC global buoy/ship latest_obs.txt into surface records."""
    recs = []
    if not path.is_file():
        return recs
    at = {name: i for i, name in enumerate(NDBC_COLUMNS)}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#STN"):
                at = {name: i for i, name in enumerate(line.lstrip("#").split())}
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < len(at):
                continue
            try:
                stn = parts[0]      # as in the prepBUFR: one name a buoy, one side of the withheld split
                lat = float(parts[1])
                lon = float(parts[2])
                yr, mo, dy, hr, mn = map(int, parts[3:8])
                ep = datetime(yr, mo, dy, hr, mn, tzinfo=timezone.utc).timestamp()
                if ep < tmin or ep > tmax:
                    continue
                wdir = np.nan if parts[at["WDIR"]] == "MM" else float(parts[at["WDIR"]])
                wspd = np.nan if parts[at["WSPD"]] == "MM" else float(parts[at["WSPD"]])
                pres = np.nan if parts[at["PRES"]] == "MM" else float(parts[at["PRES"]]) * 100.0
                if np.isfinite(pres) and not (48000.0 <= pres <= 108500.0):
                    pres = np.nan
                atmp = np.nan if parts[at["ATMP"]] == "MM" else float(parts[at["ATMP"]]) + 273.15
                if np.isfinite(atmp) and not (180.0 <= atmp <= 335.0):
                    atmp = np.nan
                dewp = np.nan if parts[at["DEWP"]] == "MM" else float(parts[at["DEWP"]]) + 273.15
                u10 = v10 = np.nan
                if np.isfinite(wdir) and np.isfinite(wspd) and 0.0 <= wspd <= 90.0:
                    rad = math.radians(wdir)
                    u10 = -wspd * math.sin(rad)
                    v10 = -wspd * math.cos(rad)
                qv2m = np.nan
                if np.isfinite(dewp) and np.isfinite(pres) and pres > 50000.0:
                    td_c = dewp - 273.15
                    es = 611.2 * math.exp(17.67 * td_c / (td_c + 243.5))
                    qv2m = 0.622 * es / max(pres - 0.378 * es, 1000.0)
                if np.isfinite(pres) or np.isfinite(atmp) or np.isfinite(u10):
                    recs.append({
                        "lat": lat, "lon": lon, "elev_m": 0.0,
                        "psfc_pa": pres, "T2m_k": atmp, "qv2m": qv2m,
                        "u10": u10, "v10": v10, "epoch": ep, "station": stn,
                    })
            except Exception:
                continue
    return recs


def decode_prepbufr(lib: ctypes.CDLL, path: Path, tmin: float, tmax: float) -> tuple[dict[int, dict], dict]:
    tab_a, tab_b, tab_d = extract_dx_tables(path)
    nodes, _ = build_c_nodes(tab_b, tab_d)
    fxy_by_mnem = {mnem: int(fxy) for fxy, (mnem, _) in tab_d.items()}
    fam_map = {
        "ADPUPA": 0,
        "AIRCFT": 1,
        "AIRCAR": 1,
        "ADPSFC": 2,
        "SFCSHP": 2,
        "SATWND": 3,
    }
    wfxy, wfam = [], []
    for mnem, fid in fam_map.items():
        if mnem in fxy_by_mnem:
            wfxy.append(fxy_by_mnem[mnem])
            wfam.append(fid)

    c_wfxy = (ctypes.c_int * len(wfxy))(*wfxy)
    c_wfam = (ctypes.c_int * len(wfam))(*wfam)
    out_ptr = ctypes.POINTER(CPrepRec)()
    out_cnt = ctypes.c_size_t(0)
    sub_ok = ctypes.c_int(0)
    align_bad = ctypes.c_int(0)
    rc = lib.decode_prepbufr_file(
        str(path).encode("utf-8"), nodes, len(nodes),
        c_wfxy, c_wfam, len(wfxy), tmin, tmax,
        ctypes.byref(out_ptr), ctypes.byref(out_cnt),
        ctypes.byref(sub_ok), ctypes.byref(align_bad),
    )
    _check_read(path, rc)

    n = out_cnt.value
    dtype = np.dtype([
        ("fam", "<i4"), ("_pad", "<i4"),
        ("lat", "<f8"), ("lon", "<f8"), ("p_pa", "<f8"), ("z_m", "<f8"),
        ("elev_m", "<f8"), ("T_k", "<f8"), ("qv", "<f8"), ("u", "<f8"),
        ("v", "<f8"), ("epoch", "<f8"), ("station", "S16"),
    ])
    assert dtype.itemsize == ctypes.sizeof(CPrepRec), (dtype.itemsize, ctypes.sizeof(CPrepRec))
    by_fam: dict[int, dict[str, np.ndarray]] = {}
    if n > 0:
        raw_arr = np.ctypeslib.as_array(
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(n * dtype.itemsize,)
        ).view(dtype).copy()
        lib.free_buf(out_ptr)
        for fid in (*PREP_FAMILIES, AIRCRAFT_REFUSED, SURFACE_REFUSED):
            sub = raw_arr[raw_arr["fam"] == fid]
            st_u = np.array([b.split(b"\x00", 1)[0].decode("ascii", "replace").strip() for b in sub["station"]], dtype="<U16")
            by_fam[fid] = {
                "lat": sub["lat"].astype(np.float32),
                "lon": sub["lon"].astype(np.float32),
                "p_pa": sub["p_pa"].astype(np.float32),
                "z_m": sub["z_m"].astype(np.float32),
                "elev_m": sub["elev_m"].astype(np.float32),
                "T_k": sub["T_k"].astype(np.float32),
                "qv": sub["qv"].astype(np.float32),
                "u": sub["u"].astype(np.float32),
                "v": sub["v"].astype(np.float32),
                "epoch": sub["epoch"].astype(np.float64),
                "station": st_u,
            }
    else:
        for fid in (*PREP_FAMILIES, AIRCRAFT_REFUSED, SURFACE_REFUSED):
            by_fam[fid] = {k: np.array([], dtype=np.float32) for k in ("lat", "lon", "p_pa", "z_m", "elev_m", "T_k", "qv", "u", "v")}
            by_fam[fid]["epoch"] = np.array([], dtype=np.float64)
            by_fam[fid]["station"] = np.array([], dtype="<U16")

    return by_fam, {"subsets_decoded": sub_ok.value, "align_mismatches": align_bad.value,
                    "records": sum(len(by_fam[f]["lat"]) for f in PREP_FAMILIES),
                    "satellite_winds_of_low_confidence_left_out": ctypes.c_int.in_dll(lib, "g_satwnd_low_confidence").value}


def decode_gpsro(lib: ctypes.CDLL, path: Path, tmin: float, tmax: float) -> tuple[dict[str, np.ndarray], dict]:
    tab_a, tab_b, tab_d = extract_dx_tables(path)
    nodes, _ = build_c_nodes(tab_b, tab_d)
    fxy_by_mnem = {mnem: int(fxy) for fxy, (mnem, _) in tab_d.items()}
    target_fxy = fxy_by_mnem.get("NC003010", 361160)

    out_ptr = ctypes.POINTER(CRoRec)()
    out_cnt = ctypes.c_size_t(0)
    profs_kept = ctypes.c_int(0)
    profs_bad = ctypes.c_int(0)
    align_bad = ctypes.c_int(0)
    rc = lib.decode_gpsro_file(
        str(path).encode("utf-8"), nodes, len(nodes),
        target_fxy, tmin, tmax,
        ctypes.byref(out_ptr), ctypes.byref(out_cnt),
        ctypes.byref(profs_kept), ctypes.byref(align_bad), ctypes.byref(profs_bad),
    )
    _check_read(path, rc)

    n = out_cnt.value
    dtype = np.dtype([
        ("lat", "<f8"), ("lon", "<f8"), ("z_m", "<f8"),
        ("p_pa", "<f8"), ("N_obs", "<f8"), ("epoch", "<f8"),
        ("station", "S24"),
    ])
    assert dtype.itemsize == ctypes.sizeof(CRoRec), (dtype.itemsize, ctypes.sizeof(CRoRec))
    if n > 0:
        raw_arr = np.ctypeslib.as_array(
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(n * dtype.itemsize,)
        ).view(dtype).copy()
        lib.free_buf(out_ptr)
        st_u = np.array([b.split(b"\x00", 1)[0].decode("ascii", "replace").strip() for b in raw_arr["station"]], dtype="<U24")
        out = {
            "lat": raw_arr["lat"].astype(np.float32),
            "lon": raw_arr["lon"].astype(np.float32),
            "z_m": raw_arr["z_m"].astype(np.float32),
            "p_pa": raw_arr["p_pa"].astype(np.float32),
            "N_obs": raw_arr["N_obs"].astype(np.float32),
            "epoch": raw_arr["epoch"].astype(np.float64),
            "station": st_u,
        }
    else:
        out = {
            "lat": np.array([], dtype=np.float32),
            "lon": np.array([], dtype=np.float32),
            "z_m": np.array([], dtype=np.float32),
            "p_pa": np.array([], dtype=np.float32),
            "N_obs": np.array([], dtype=np.float32),
            "epoch": np.array([], dtype=np.float64),
            "station": np.array([], dtype="<U24"),
        }
    return out, {"profiles_kept": profs_kept.value, "profiles_marked_bad_left_out": profs_bad.value, "align_mismatches": align_bad.value, "records": n}


#: NCEP aircraft dump message types (NC004xxx) and what they hold. A dump file's own Table A decides which are read:
#: every NC004 type it defines.
AIRCRAFT_DUMP_TYPES = {
    "NC004001": "AIREP", "NC004002": "PIREP", "NC004003": "AMDAR (alphanumeric)", "NC004004": "MDCRS ACARS",
    "NC004006": "AMDAR (BUFR)", "NC004009": "Canadian AMDAR", "NC004010": "TAMDAR", "NC004011": "Korean AMDAR",
    "NC004103": "AMDAR (BUFR)",
}


#: NCAR GDEX ds351.0 (CC BY 4.0): the citation its data carry wherever they are used.
DS351_CITATION = ("NCEP ADP Global Upper Air Observational Weather Data, October 1999 - continuing (NCAR GDEX "
                  "d351000), https://doi.org/10.5065/39C5-Z211, CC BY 4.0")
DS351_NAME = re.compile(r"gdas\.air(car|cft)\.t\d\dz\.\d{8}\.bufr")


def aircraft_dump_files(raw_dir: Path) -> list[Path]:
    """NCEP aircraft dumps in the raw folder (``gdas.aircar.tHHz.YYYYMMDD.bufr``, ``gdas.aircft...``, or the
    operational ``gdas.tHHz.aircar.tm00.bufr_d``): the non-restricted prepBUFR (``prepbufr*.nr``) carries no AIRCAR
    (MDCRS ACARS) message, and NCAR ds351.0 (``gdasupaobs.YYYYMMDD.tar.gz``) carries both dumps."""
    found = {p for pat in ("*aircar*", "*aircft*") for p in raw_dir.glob(pat) if p.is_file()}
    return sorted(p for p in found if "prepbufr" not in p.name and not p.name.endswith((".gz", ".tar", ".json")))


def decode_aircraft_dump(lib: ctypes.CDLL, path: Path, tmin: float, tmax: float) -> tuple[dict[str, np.ndarray], dict]:
    """One NCEP aircraft dump file: one record a report inside [tmin, tmax] with a pressure (reported, or from its
    pressure altitude by the ICAO standard atmosphere) and a temperature or a wind whose quality mark is 0-3."""
    tab_a, tab_b, tab_d = extract_dx_tables(path)
    nodes, _ = build_c_nodes(tab_b, tab_d)
    types = sorted((mnem, int(fxy)) for fxy, (mnem, _) in tab_d.items() if mnem.startswith("NC004"))
    nw = len(types)
    c_wfxy = (ctypes.c_int * max(nw, 1))(*[f for _, f in types])
    per_sub = (ctypes.c_int * max(nw, 1))()
    per_win = (ctypes.c_int * max(nw, 1))()
    per_kept = (ctypes.c_int * max(nw, 1))()
    drop = (ctypes.c_int * 2)()
    qm_hist = (ctypes.c_int * 32)()
    out_ptr = ctypes.POINTER(CPrepRec)()
    out_cnt = ctypes.c_size_t(0)
    align_bad = ctypes.c_int(0)
    rc = lib.decode_aircraft_dump_file(
        str(path).encode("utf-8"), nodes, len(nodes), c_wfxy, nw, tmin, tmax,
        ctypes.byref(out_ptr), ctypes.byref(out_cnt), per_sub, per_win, per_kept, drop, qm_hist,
        ctypes.byref(align_bad),
    )
    _check_read(path, rc)
    n = out_cnt.value
    dtype = np.dtype([
        ("fam", "<i4"), ("_pad", "<i4"),
        ("lat", "<f8"), ("lon", "<f8"), ("p_pa", "<f8"), ("z_m", "<f8"),
        ("elev_m", "<f8"), ("T_k", "<f8"), ("qv", "<f8"), ("u", "<f8"),
        ("v", "<f8"), ("epoch", "<f8"), ("station", "S16"),
    ])
    if n > 0:
        raw_arr = np.ctypeslib.as_array(
            ctypes.cast(out_ptr, ctypes.POINTER(ctypes.c_uint8)), shape=(n * dtype.itemsize,)
        ).view(dtype).copy()
        lib.free_buf(out_ptr)
    else:
        raw_arr = np.zeros(0, dtype=dtype)
    out = {
        "lat": raw_arr["lat"].astype(np.float32), "lon": raw_arr["lon"].astype(np.float32),
        "p_pa": raw_arr["p_pa"].astype(np.float32), "z_m": raw_arr["z_m"].astype(np.float32),
        "elev_m": raw_arr["elev_m"].astype(np.float32), "T_k": raw_arr["T_k"].astype(np.float32),
        "qv": raw_arr["qv"].astype(np.float32), "u": raw_arr["u"].astype(np.float32),
        "v": raw_arr["v"].astype(np.float32), "epoch": raw_arr["epoch"].astype(np.float64),
        "station": np.array([b.split(b"\x00", 1)[0].decode("ascii", "replace").strip() for b in raw_arr["station"]],
                            dtype="<U16"),
    }
    qm = lambda base: {("missing" if i == 15 else ("other" if i == 14 else str(i))): int(qm_hist[base + i])
                       for i in range(16) if qm_hist[base + i]}
    stats = {
        "types": {m: {"kind": AIRCRAFT_DUMP_TYPES.get(m, "aircraft"), "reports": int(per_sub[i]),
                      "in_window": int(per_win[i]), "kept": int(per_kept[i])} for i, (m, _) in enumerate(types)},
        "dropped_no_pressure": int(drop[0]), "dropped_no_usable_temperature_or_wind": int(drop[1]),
        "temperature_quality_marks": qm(0), "wind_quality_marks": qm(16),
        "align_mismatches": align_bad.value, "records": n,
    }
    return out, stats


#: Two aircraft records closer than all of these are one report carried twice (the prepBUFR AIRCFT and the aircft
#: dump's AMDAR, the same AMDAR in its alphanumeric and BUFR forms, or a dump repeating a report): their times,
#: positions (rounded to whole minutes of arc in the alphanumeric form), pressures and temperatures differ by
#: rounding only.
AIRCRAFT_TWIN_SECONDS = 60.0
AIRCRAFT_TWIN_DEGREES = 0.02
AIRCRAFT_TWIN_PA = 300.0
AIRCRAFT_TWIN_K = 0.5


#: Two winds of one report differ by rounding only (the dump's speeds in whole knots, prepBUFR's u and v to 0.1 m/s).
AIRCRAFT_TWIN_MS = 2.0


def dedup_aircraft(d: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], int]:
    """One record a report when several sources carry it; the record that comes first is kept (prepBUFR first,
    which carries its quality-control events, then the dumps in file order), and takes the temperature or the wind
    it lacks from its twin: prepBUFR carries one report as a temperature record and a wind record."""
    n = len(d["lat"])
    if n == 0:
        return d, 0
    d = {k: v.copy() for k, v in d.items()}
    ep = d["epoch"].astype(np.float64)
    lat = d["lat"].astype(np.float64)
    lon = d["lon"].astype(np.float64)
    p = d["p_pa"].astype(np.float64)
    tk = d["T_k"].astype(np.float64)
    has_uv = "u" in d and "v" in d
    uu = d["u"].astype(np.float64) if has_uv else np.full(n, np.nan)
    vv = d["v"].astype(np.float64) if has_uv else np.full(n, np.nan)
    cell = AIRCRAFT_TWIN_DEGREES
    kt = np.floor(ep / AIRCRAFT_TWIN_SECONDS).astype(np.int64)
    ky = np.floor(lat / cell).astype(np.int64)
    kx = np.floor(lon / cell).astype(np.int64)
    grid: dict[tuple[int, int, int], list[int]] = {}
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        twin = False
        for a in (kt[i] - 1, kt[i], kt[i] + 1):
            for b in (ky[i] - 1, ky[i], ky[i] + 1):
                for c in (kx[i] - 1, kx[i], kx[i] + 1):
                    for j in grid.get((a, b, c), ()):
                        if (abs(ep[i] - ep[j]) <= AIRCRAFT_TWIN_SECONDS and abs(lat[i] - lat[j]) <= cell
                                and abs(lon[i] - lon[j]) <= cell and abs(p[i] - p[j]) <= AIRCRAFT_TWIN_PA
                                and not (np.isfinite(tk[i]) and np.isfinite(tk[j])
                                         and abs(tk[i] - tk[j]) > AIRCRAFT_TWIN_K)
                                and not (np.isfinite(uu[i]) and np.isfinite(uu[j])
                                         and math.hypot(uu[i] - uu[j], vv[i] - vv[j]) > AIRCRAFT_TWIN_MS)):
                            twin = True
                            if np.isfinite(tk[i]) and not np.isfinite(tk[j]):
                                tk[j] = tk[i]
                                d["T_k"][j] = d["T_k"][i]
                            if has_uv and np.isfinite(uu[i]) and not np.isfinite(uu[j]):
                                uu[j], vv[j] = uu[i], vv[i]
                                d["u"][j], d["v"][j] = d["u"][i], d["v"][i]
                            break
                    if twin:
                        break
                if twin:
                    break
            if twin:
                break
        if twin:
            keep[i] = False
        else:
            grid.setdefault((kt[i], ky[i], kx[i]), []).append(i)
    return {k: v[keep] for k, v in d.items()}, int(n - int(keep.sum()))


def leave_out_refused(d: dict[str, np.ndarray], refused: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Aircraft dump records without the temperatures and winds that NOAA refused in the prepBUFR. A dump carries the same
    reports without NOAA's marks, and ``dedup_aircraft`` would fill the refused value from it. The same report is told as
    there; a record left with neither temperature nor wind is dropped."""
    gone = {"temperatures": 0, "winds": 0}
    if not len(d["lat"]) or not len(refused["lat"]):
        return d, gone
    d = {k: v.copy() for k, v in d.items()}
    order = np.argsort(d["epoch"], kind="stable")
    ep = d["epoch"][order]
    r = {k: refused[k].astype(np.float64) for k in ("lat", "lon", "p_pa", "T_k", "u", "v", "epoch")}
    first = np.searchsorted(ep, r["epoch"] - AIRCRAFT_TWIN_SECONDS, "left")
    last = np.searchsorted(ep, r["epoch"] + AIRCRAFT_TWIN_SECONDS, "right")
    bad_t, bad_w = np.zeros(len(ep), dtype=bool), np.zeros(len(ep), dtype=bool)
    for i in range(len(first)):
        j = order[first[i]:last[i]]
        j = j[(np.abs(d["lat"][j] - r["lat"][i]) <= AIRCRAFT_TWIN_DEGREES) & (np.abs(d["lon"][j] - r["lon"][i]) <= AIRCRAFT_TWIN_DEGREES)
              & ~(np.abs(d["p_pa"][j] - r["p_pa"][i]) > AIRCRAFT_TWIN_PA)]
        bad_t[j] |= np.abs(d["T_k"][j] - r["T_k"][i]) <= AIRCRAFT_TWIN_K
        bad_w[j] |= np.hypot(d["u"][j] - r["u"][i], d["v"][j] - r["v"][i]) <= AIRCRAFT_TWIN_MS
    d["T_k"][bad_t] = np.nan
    d["u"][bad_w] = d["v"][bad_w] = np.nan
    gone = {"temperatures": int(bad_t.sum()), "winds": int(bad_w.sum())}
    keep = np.isfinite(d["T_k"]) | np.isfinite(d["u"])
    return {k: v[keep] for k, v in d.items()}, gone


#: A buoy's report in NDBC's text and one in the prepBUFR closer than this are the same hour's report. The place is asked
#: too: a buoy and a land station can have the same number.
BUOY_TWIN_SECONDS = 1800.0
BUOY_TWIN_DEGREES = 0.25


def buoys_not_in_prepbufr(recs: list[dict[str, Any]], prep: list[dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    """NDBC's text records without those the prepBUFR carries as well (used, or refused by NOAA)."""
    have: dict[str, list[tuple[float, float, float]]] = {}
    names = {r["station"] for r in recs}
    for d in prep:
        for i in np.flatnonzero(np.isin(d["station"], sorted(names))) if names else ():
            have.setdefault(str(d["station"][i]), []).append((float(d["epoch"][i]), float(d["lat"][i]), float(d["lon"][i])))
    twin = lambda r: any(abs(ep - r["epoch"]) <= BUOY_TWIN_SECONDS and abs(la - r["lat"]) <= BUOY_TWIN_DEGREES
                         and abs((lo - r["lon"] + 180.0) % 360.0 - 180.0) <= BUOY_TWIN_DEGREES
                         for ep, la, lo in have.get(r["station"], ()))
    return [r for r in recs if not twin(r)]


#: The aircraft temperature screen (WOOF-RDA 1.2.9). Most dump reports carry no NCEP quality mark (2025-01-06 12Z:
#: 47,893 of the aircar dump's 48,163 temperatures unmarked), and some aircraft report a temperature that hardly
#: moves while they climb or descend through tens of kelvin of the atmosphere's lapse: a stuck sensor. 2025-01-06
#: 09-15Z had 34 such aircraft, 267-276 K wherever they reported, from the ground to 206 hPa (an independent walk of the
#: dump reads the same values). The day's 5,727 aircraft temperatures above 300 hPa warmer than 260 K, all but one of
#: them from those aircraft, were 39 K or more above the standard atmosphere (median 47 K).
#: An aircraft is stuck when it has at least ``AIRCRAFT_STUCK_MIN_REPORTS`` temperatures, the standard atmosphere's
#: temperature changes by at least ``AIRCRAFT_STUCK_MIN_SPAN_K`` across the pressures it reported at, and its own
#: temperatures span less than ``AIRCRAFT_STUCK_RATIO`` of that change (the stuck aircraft of 2025-01-06: 0.07 to
#: 0.15; every aircraft of 2023-03-31 and every other of 2025-01-06 spanning 20 K: 0.29 or more).
AIRCRAFT_STUCK_MIN_REPORTS = 5
AIRCRAFT_STUCK_MIN_SPAN_K = 20.0
AIRCRAFT_STUCK_RATIO = 0.25

#: Gross limits on an aircraft temperature, as its departure from the standard atmosphere at its pressure (K): above
#: ``AIRCRAFT_GROSS_SPLIT_PA`` and at or below it. Radiosondes of 2023-03-31 and 2025-01-06 12Z depart by -59 to
#: +25 K at pressures above 150 hPa, the aircraft temperatures left by the whole screen by -37 to +22 K.
AIRCRAFT_GROSS_SPLIT_PA = 70000.0
AIRCRAFT_GROSS_UPPER_K = (-50.0, 30.0)
AIRCRAFT_GROSS_LOWER_K = (-90.0, 45.0)

#: An aircraft with at least ``AIRCRAFT_GROSS_MIN`` temperatures, and at least this share of its temperatures,
#: outside the gross limits has all its temperatures left out (a stuck sensor at cruise, where the stuck screen
#: has no lapse to judge by); otherwise only those outside are.
AIRCRAFT_GROSS_SHARE = 0.2
AIRCRAFT_GROSS_MIN = 3


def standard_atmosphere_temperature(p_pa: np.ndarray) -> np.ndarray:
    """Temperature (K) of the ICAO standard atmosphere at a pressure (Pa): the helper's ``std_atm_pressure`` turned
    round (lapse 6.5 K/km to 11 km, isothermal 216.65 K to 20 km, then warming 1 K/km)."""
    p = np.maximum(np.asarray(p_pa, dtype=np.float64), 1.0)
    h_low = (1.0 - (p / 101325.0) ** (1.0 / 5.25588)) / 2.25577e-5
    h_high = 20000.0 + ((p / 5474.889) ** (-1.0 / 34.16319) - 1.0) / 4.61574e-6
    return np.where(p >= 22632.06, 288.15 - 0.0065 * h_low,
                    np.where(p >= 5474.889, 216.65, 216.65 + 0.001 * (h_high - 20000.0)))


def screen_aircraft_temperatures(d: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Leave out the temperatures of stuck or broken aircraft sensors (all of an aircraft's temperatures) and single
    temperatures outside the gross limits. Winds are kept; a record left with neither is dropped."""
    stats: dict[str, Any] = {"aircraft_stuck": 0, "aircraft_outside_gross_limits": 0,
                             "temperatures_of_those_aircraft_left_out": 0, "single_temperatures_left_out": 0,
                             "records_dropped": 0, "aircraft_left_out": []}
    n_rec = len(d["lat"])
    if n_rec == 0:
        return d, stats
    t_k = d["T_k"].astype(np.float64)
    p = d["p_pa"].astype(np.float64)
    idx = np.flatnonzero(np.isfinite(t_k) & np.isfinite(p) & (p > 0.0))
    if idx.size == 0:
        return d, stats
    ids, inv = np.unique(np.asarray(d["station"])[idx], return_inverse=True)
    ng = len(ids)
    n = np.bincount(inv, minlength=ng)
    t_lo = np.full(ng, np.inf)
    t_hi = np.full(ng, -np.inf)
    p_lo = np.full(ng, np.inf)
    p_hi = np.full(ng, -np.inf)
    np.minimum.at(t_lo, inv, t_k[idx])
    np.maximum.at(t_hi, inv, t_k[idx])
    np.minimum.at(p_lo, inv, p[idx])
    np.maximum.at(p_hi, inv, p[idx])
    span = standard_atmosphere_temperature(p_hi) - standard_atmosphere_temperature(p_lo)
    stuck = ((n >= AIRCRAFT_STUCK_MIN_REPORTS) & (span >= AIRCRAFT_STUCK_MIN_SPAN_K)
             & ((t_hi - t_lo) < AIRCRAFT_STUCK_RATIO * span))
    dep = t_k[idx] - standard_atmosphere_temperature(p[idx])
    upper = p[idx] < AIRCRAFT_GROSS_SPLIT_PA
    lo = np.where(upper, AIRCRAFT_GROSS_UPPER_K[0], AIRCRAFT_GROSS_LOWER_K[0])
    hi = np.where(upper, AIRCRAFT_GROSS_UPPER_K[1], AIRCRAFT_GROSS_LOWER_K[1])
    gross = (dep < lo) | (dep > hi)
    n_gross = np.bincount(inv, weights=gross.astype(np.float64), minlength=ng)
    broken = (n_gross >= AIRCRAFT_GROSS_MIN) & (n_gross >= AIRCRAFT_GROSS_SHARE * n) & ~stuck
    whole = (stuck | broken)[inv]
    out = {k: v.copy() for k, v in d.items()}
    out["T_k"][idx[whole | gross]] = np.nan
    stats.update({
        "aircraft_stuck": int(stuck.sum()), "aircraft_outside_gross_limits": int(broken.sum()),
        "temperatures_of_those_aircraft_left_out": int(whole.sum()),
        "single_temperatures_left_out": int((gross & ~whole).sum()),
        "aircraft_left_out": sorted(str(x) for x in ids[stuck | broken]),
    })
    has_wind = np.isfinite(out["u"]) & np.isfinite(out["v"]) if "u" in out and "v" in out else np.zeros(n_rec, bool)
    keep = np.isfinite(out["T_k"]) | has_wind
    stats["records_dropped"] = int(n_rec - int(keep.sum()))
    return {k: v[keep] for k, v in out.items()}, stats


def concat_dicts(dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = list(dicts[0].keys())
    return {k: np.concatenate([d[k] for d in dicts]) for k in keys}


def ingest_global_obs(
    raw_dir: Path,
    out_dir: Path,
    start_utc: str = "2026-12-08T00:00:00Z",
    end_utc: str = "2026-12-08T06:00:00Z",
    mesh_archive_bytes: int = 106099154,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmin = datetime.fromisoformat(start_utc.replace("Z", "+00:00")).timestamp()
    tmax = datetime.fromisoformat(end_utc.replace("Z", "+00:00")).timestamp()
    tmid = 0.5 * (tmin + tmax)

    lib = _compile_helper()
    source_stats: dict[str, Any] = {}
    prep_by_fam: dict[int, list[dict[str, np.ndarray]]] = {
        fid: [] for fid in (*PREP_FAMILIES, AIRCRAFT_REFUSED, SURFACE_REFUSED)}

    for fn in sorted(raw_dir.glob("*prepbufr*")):
        by_fam, st = decode_prepbufr(lib, fn, tmin, tmax)
        source_stats[fn.name] = {**st, "bytes": fn.stat().st_size}
        for fid, rows in prep_by_fam.items():
            rows.append(by_fam[fid])
    acft_refused = concat_dicts(prep_by_fam[AIRCRAFT_REFUSED]) if prep_by_fam[AIRCRAFT_REFUSED] else None

    # Aircraft from the NCEP dumps beside the prepBUFR (NCAR ds351.0): the non-restricted prepBUFR has no AIRCAR.
    for fn in aircraft_dump_files(raw_dir):
        d_ac, st = decode_aircraft_dump(lib, fn, tmin, tmax)
        source_stats[fn.name] = {**st, "bytes": fn.stat().st_size}
        if DS351_NAME.fullmatch(fn.name):
            source_stats[fn.name]["citation"] = DS351_CITATION
        if acft_refused is not None:
            d_ac, source_stats[fn.name]["refused_by_noaa_left_out"] = leave_out_refused(d_ac, acft_refused)
        prep_by_fam[1].append(d_ac)

    ndbc_path = raw_dir / "ndbc_latest.txt"
    if ndbc_path.is_file():
        ndbc_recs = parse_ndbc_latest(ndbc_path, tmin, tmax)
        n_text = len(ndbc_recs)
        ndbc_recs = buoys_not_in_prepbufr(ndbc_recs, prep_by_fam[2] + prep_by_fam[SURFACE_REFUSED])
        source_stats[ndbc_path.name] = {"records": len(ndbc_recs), "also_in_the_prepbufr_left_out": n_text - len(ndbc_recs),
                                        "bytes": ndbc_path.stat().st_size}
        if ndbc_recs:
            prep_by_fam[2].append({
                "lat": np.array([r["lat"] for r in ndbc_recs], dtype=np.float32),
                "lon": np.array([r["lon"] for r in ndbc_recs], dtype=np.float32),
                "p_pa": np.array([r["psfc_pa"] for r in ndbc_recs], dtype=np.float32),
                "z_m": np.full(len(ndbc_recs), np.nan, dtype=np.float32),
                "elev_m": np.array([r["elev_m"] for r in ndbc_recs], dtype=np.float32),
                "T_k": np.array([r["T2m_k"] for r in ndbc_recs], dtype=np.float32),
                "qv": np.array([r["qv2m"] for r in ndbc_recs], dtype=np.float32),
                "u": np.array([r["u10"] for r in ndbc_recs], dtype=np.float32),
                "v": np.array([r["v10"] for r in ndbc_recs], dtype=np.float32),
                "epoch": np.array([r["epoch"] for r in ndbc_recs], dtype=np.float64),
                "station": np.array([r["station"] for r in ndbc_recs], dtype="<U16"),
            })

    raob_raw = concat_dicts(prep_by_fam[0])
    acft_raw, acft_dups = dedup_aircraft(concat_dicts(prep_by_fam[1]))
    source_stats["aircraft_duplicates_removed"] = acft_dups
    acft_raw, source_stats["aircraft_temperature_screen"] = screen_aircraft_temperatures(acft_raw)
    sfc_raw = concat_dicts(prep_by_fam[2])
    satwnd_raw = concat_dicts(prep_by_fam[3])

    gpsro_list = []
    for fn in sorted(raw_dir.glob("*gpsro*")):
        d_ro, st = decode_gpsro(lib, fn, tmin, tmax)
        source_stats[fn.name] = {**st, "bytes": fn.stat().st_size}
        gpsro_list.append(d_ro)
    gpsro_raw = concat_dicts(gpsro_list) if gpsro_list else {
        "lat": np.array([], dtype=np.float32), "lon": np.array([], dtype=np.float32),
        "z_m": np.array([], dtype=np.float32), "p_pa": np.array([], dtype=np.float32),
        "N_obs": np.array([], dtype=np.float32), "epoch": np.array([], dtype=np.float64),
        "station": np.array([], dtype="<U24"),
    }

    bundles: dict[str, dict[str, np.ndarray]] = {
        "global_raob": {
            "lat": raob_raw["lat"], "lon": raob_raw["lon"],
            "p_pa": raob_raw["p_pa"], "z_m": raob_raw["z_m"],
            "T_k": raob_raw["T_k"], "qv": raob_raw["qv"],
            "u": raob_raw["u"], "v": raob_raw["v"],
            "epoch": raob_raw["epoch"], "station": raob_raw["station"],
        },
        "global_aircraft": {
            "lat": acft_raw["lat"], "lon": acft_raw["lon"],
            "p_pa": acft_raw["p_pa"], "T_k": acft_raw["T_k"],
            "u": acft_raw["u"], "v": acft_raw["v"],
            "epoch": acft_raw["epoch"], "station": acft_raw["station"],
        },
        "global_sfc": {
            "lat": sfc_raw["lat"], "lon": sfc_raw["lon"],
            "elev_m": sfc_raw["elev_m"], "psfc_pa": sfc_raw["p_pa"],
            "T2m_k": sfc_raw["T_k"], "qv2m": sfc_raw["qv"],
            "u10": sfc_raw["u"], "v10": sfc_raw["v"],
            "epoch": sfc_raw["epoch"], "station": sfc_raw["station"],
        },
        "global_satwnd": {
            "lat": satwnd_raw["lat"], "lon": satwnd_raw["lon"],
            "p_pa": satwnd_raw["p_pa"], "u": satwnd_raw["u"], "v": satwnd_raw["v"],
            "epoch": satwnd_raw["epoch"], "station": satwnd_raw["station"],
        },
        "global_gpsro": {
            "lat": gpsro_raw["lat"], "lon": gpsro_raw["lon"],
            "z_m": gpsro_raw["z_m"], "p_pa": gpsro_raw["p_pa"],
            "N_obs": gpsro_raw["N_obs"],
            "epoch": gpsro_raw["epoch"], "station": gpsro_raw["station"],
        },
    }

    manifest_fams: dict[str, Any] = {}
    for name, data in bundles.items():
        st = data["station"]
        if name == "global_satwnd" and len(st) > 0:
            # Withheld by boxes of 2 degrees, all satellites together: with a name a wind a used wind stood 35 km from
            # each withheld one, and the withheld winds checked little.
            lat_b = np.floor(data["lat"] / 2.0).astype(np.int32)
            lon_b = np.floor(data["lon"] / 2.0).astype(np.int32)
            st = np.array([f"box_{la:+03d}_{lo:+04d}" for la, lo in zip(lat_b, lon_b)], dtype="<U24")
            data["station"] = st

        split_w = assign_disjoint_split(name, st, withheld_pct=25)
        data["split_withheld"] = split_w

        npz_path = out_dir / f"{name}.npz"
        np.savez_compressed(npz_path, **data)

        n_tot = int(len(st))
        n_w = int(split_w.sum())
        n_tr = n_tot - n_w
        tr_ids = set(st[~split_w].tolist())
        wi_ids = set(st[split_w].tolist())
        overlap = len(tr_ids & wi_ids)
        assert overlap == 0

        if n_tot > 0:
            _, first_idx = np.unique(st, return_index=True)
            st_regions = classify_region(data["lat"][first_idx], data["lon"][first_idx])
            obs_regions = classify_region(data["lat"], data["lon"])
            ep = data["epoch"]
            min_utc = datetime.fromtimestamp(float(ep.min()), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            max_utc = datetime.fromtimestamp(float(ep.max()), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            n_first_half = int((ep <= tmid).sum())
            n_second_half = int((ep > tmid).sum())
        else:
            st_regions = {}
            obs_regions = {}
            min_utc = max_utc = None
            n_first_half = n_second_half = 0

        phys_stats = {}
        for k, arr in data.items():
            if k in ("station", "split_withheld", "epoch"):
                continue
            fin = arr[np.isfinite(arr)]
            if len(fin) > 0:
                phys_stats[k] = {
                    "finite": int(len(fin)),
                    "min": round(float(fin.min()), 5),
                    "median": round(float(np.median(fin)), 5),
                    "max": round(float(fin.max()), 5),
                }
            else:
                phys_stats[k] = {"finite": 0}

        manifest_fams[name] = {
            "path": str(npz_path),
            "size_bytes": npz_path.stat().st_size,
            "obs_total": n_tot,
            "obs_train": n_tr,
            "obs_withheld": n_w,
            "unique_ids_total": len(tr_ids) + len(wi_ids),
            "unique_ids_train": len(tr_ids),
            "unique_ids_withheld": len(wi_ids),
            "station_id_overlap": overlap,
            "window_utc": {"min": min_utc, "max": max_utc, "count_00_03Z": n_first_half, "count_03_06Z": n_second_half},
            "unique_ids_by_region": st_regions,
            "obs_by_region": obs_regions,
            "field_stats": phys_stats,
        }

    raw_files = {p.name: p.stat().st_size for p in sorted(raw_dir.iterdir()) if p.is_file()}
    obs_dl_bytes = sum(raw_files.values())
    total_dl_bytes = obs_dl_bytes + mesh_archive_bytes

    manifest = {
        "schema": "woof-gda.global-obs-manifest/v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window_utc": {"start": start_utc, "end": end_utc},
        "bandwidth_accounting": {
            "mesh_archive_bytes": mesh_archive_bytes,
            "mesh_archive_mb": round(mesh_archive_bytes / 1e6, 3),
            "obs_raw_files_bytes": raw_files,
            "obs_downloaded_bytes": obs_dl_bytes,
            "obs_downloaded_mb": round(obs_dl_bytes / 1e6, 3),
            "gfs_init_downloaded_bytes": 0,
            "grand_total_downloaded_bytes": total_dl_bytes,
            "grand_total_downloaded_mb": round(total_dl_bytes / 1e6, 3),
            "under_120mb_obs_cap": obs_dl_bytes < 120_000_000,
            "under_250mb_total_cap": total_dl_bytes < 250_000_000,
        },
        "sources": source_stats,
        "families": manifest_fams,
        "all_families_overlap_zero": all(v["station_id_overlap"] == 0 for v in manifest_fams.values()),
    }

    manifest_path = out_dir / "global_obs_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="WOOF-RDA global_4dvar standalone global observation ingester")
    ap.add_argument("--raw-dir", type=Path, default=Path("<work_dir>"))
    ap.add_argument("--out-dir", type=Path, default=Path("<work_dir>"))
    ap.add_argument("--start-utc", default="2026-12-08T00:00:00Z")
    ap.add_argument("--end-utc", default="2026-12-08T06:00:00Z")
    ap.add_argument("--mesh-bytes", type=int, default=0)
    args = ap.parse_args()
    manifest = ingest_global_obs(args.raw_dir, args.out_dir, args.start_utc, args.end_utc, mesh_archive_bytes=args.mesh_bytes)
    print(json.dumps({
        "bandwidth": manifest["bandwidth_accounting"],
        "sources": manifest["sources"],
        "all_overlap_zero": manifest["all_families_overlap_zero"],
        "summary": {
            k: {
                "obs": f"{v['obs_train']}/{v['obs_withheld']} (tot {v['obs_total']})",
                "ids": f"{v['unique_ids_train']}/{v['unique_ids_withheld']} (overlap={v['station_id_overlap']})",
                "window": v["window_utc"],
            }
            for k, v in manifest["families"].items()
        }
    }, indent=2))


if __name__ == "__main__":
    main()
