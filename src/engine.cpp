#include "data.hpp"
constexpr int F = 337;
// Binary interchange with compact.py. Keep field order and widths aligned.
struct Row {
    int k, i, y, n, u, a;
    float x[F];
};
struct Touch {
    int i, first, last, v = 0, f = 0, m = 0, vt = N, prev = N, sessions = 0, total = 0, dwell = -1,
                        live = 0, tail = 0, best = 0, pause = 0, idx = -1;
};
struct Ad {
    int id, l, n = 0, n1 = 0, n6 = 0, n7 = 0, nhr = 0, v = 0, f = 0, f1 = 0, m = 0, m1 = 0, m7 = 0,
               m6 = 0, ret = 0, deep = 0, one = 0, first = 0, last = N, mLast = N, fLast = N,
               early = 0, late = 0, delayed = 0;
    float pop = 0, norm = 0, attention = 0, interest = 0, quality = 0, duration = 0, velocity = 0;
    float globalW = 0, glIntent = 0, glContact = 0, glRecent = 0, rare = 0, near = 0, trend = 0,
          boost = 0, fresh = 0, quick = 0;
    int n15 = 0, n3 = 0, f6 = 0, rm = 0, wd = 0;
};
struct Slice {
    int u, b, e;
};
struct Peer {
    int tag = 0, count = 0, ext = 0, ematch = 0, et = N, serial = -1, both = 0, common = 0,
        latest = N;
    float base = 0, broad = 0, focus = 0, cross = 0, sim = 0;
    int commonAll = 0, recentAll = 0, lastKey = -1, lastEdge = -1, closest = INT_MAX, strong = 0;
    float global = 0, now = 0, match = 0, narrow = 0, important = 0, jac = 0;
};
struct Score {
    int tag = 0, p = -1, num = 0, other = 0, near = 0, ne = 0, xe = 0, extgap = INT_MAX, strong = 0,
        anchor = 0, multi = 0, maxcnt = 0, gap = INT_MAX, last = N;
    float affinity = 0, contact = 0, like = 0, repeated = 0, peak = 0, fresh = 0, match = 0,
          adj = 0, adjm = 0, adjf = 0, edge = 0, anchorEdge = 0, wide = 0, intent = 0, direct = 0,
          focused = 0, rare = 0, rareClose = 0, support = 0, external = 0, exBest = 0, exMany = 0,
          exDirect = 0, exOnly = 0, exIntent = 0, exact = 0, after = 0, rel = 0, spec = 0,
          prior = 0, pre = 0, cf = 0, unique = 0, co = 0;
    float walk = 0, session = 0, lastWalk = 0, seq = 0, intentWalk = 0, local = 0, rareWalk = 0,
          shared = 0, maxW = 0, peakW = 0, repeat = 0, fromFav = 0, fromMsg = 0, twoway = 0,
          aligned = 0, directed = 0, dense = 0, priorW = 0, fromOther = 0, days = 0, rank = 0,
          otherWeight = 0, temporal = 0, nearAnchor = 0, hot = 0, activity = 0, within = 0,
          fast = 0, firstSeen = 0;
    int bestRank = 999, bestGap = INT_MAX, bestStep = 999, hits = 0, total = 0, active = 0,
        common = 0, peakN = 0, peerLast = N, nearest = N, fromCurrent = 0, messages = 0,
        intentN = 0, peerFav = 0, peakIntent = 0, closeNow = 0;
    float newScore = 0, oldScore = 0;
};
struct Place {
    int n = 0, f = 0, m = 0, day = 0, last = N;
    float w = 0;
};
struct Detail {
    int pos = -1, fpos = -1, total = 0, dwell = -1, maxd = 0, valid = 0, late = 0,
        nextMsg = INT_MAX, firstAfter = N;
    int ses = -1, before = 0, after = 0, diff = 0, otherViews = 0, repeats = 0, dist = INT_MAX,
        depth = 0, breaks = 0, prev = -1, first = N, firstFav = N, under30 = 0, viewsSince = 0,
        live = 0, nearM = INT_MAX, mpos = -1;
};
struct Link {
    int time, step, seed, next;
    float strength;
};
struct Seed {
    int i, t, step, ses, intent = 0, v = 0;
    float w = 0;
};
atomic<long> nr;
int keep = 100;
void process(int group_id, Group &g, int cut, FILE *out) {
    if (g.queries.empty())
        return;
    vector<Ad> a;
    a.reserve(g.items.size());
    for (int i : g.items)
        a.push_back({product[i].id, product[i].l});
    vector<Slice> us;
    unordered_map<int, int> uid;
    vector<Touch> h;
    vector<int> last(a.size(), -1);
    auto &events = g.events;
    // One aggregated action history per buyer and local product.
    for (int p = 0, z; p < int(events.size()); p = z) {
        int u = ev[events[p]].u, b = h.size();
        for (z = p; z < int(events.size()) && ev[events[z]].u == u; z++)
            ;
        int prior = -1;
        for (int k = z - 1; k >= p; k--) {
            auto &x = ev[events[k]];
            int i = product[x.i].local, t = x.t - cut;
            if (last[i] < b) {
                last[i] = h.size();
                h.push_back({i, t, t});
            }
            auto &r = h[last[i]];
            r.last = t;
            r.idx = events[k];
            if (x.e == 0) {
                if (prior >= 0) {
                    auto &pr = h[prior];
                    int dt = t - pr.vt;
                    pr.total += min(180, dt);
                    pr.dwell = dt;
                    pr.best = max(pr.best, min(300, dt));
                    pr.live += dt >= 10 && dt < 300;
                    pr.tail += dt >= 900;
                    r.pause = dt;
                }
                prior = last[i];
                r.v++;
                r.sessions += r.vt == N || t - r.vt > 1800;
                r.prev = r.vt;
                r.vt = t;
            } else if (x.e == 1)
                r.f = t;
            else
                r.m = t;
        }
        sort(h.begin() + b, h.end(),
             [&](auto &x, auto &y) { return tie(x.last, a[x.i].id) > tie(y.last, a[y.i].id); });
        uid[u] = us.size();
        us.push_back({u, b, int(h.size())});
    }
    vector<int>().swap(events);
    vector<vector<pair<int, int>>> aud(a.size());
    for (int j = 0; j < int(us.size()); j++) {
        auto [u, b, e] = us[j];
        float w = 1 / sqrtf(e - b + 2), wg = 1 / sqrtf(buyer[u].e - buyer[u].cur + 6.f);
        int nm = 0;
        for (int p = b; p < e; p++)
            nm += h[p].m != 0;
        for (int p = b; p < e; p++) {
            auto &r = h[p];
            auto &o = a[r.i];
            o.n++;
            o.n1 += r.last >= -D;
            o.n6 += r.last >= -6 * H;
            o.n7 += r.last >= -7 * D;
            o.nhr += r.last >= -H;
            o.v += r.v;
            o.m += r.m != 0;
            o.f += r.f != 0;
            o.m1 += r.m && r.m >= -D;
            o.m6 += r.m && r.m >= -6 * H;
            o.m7 += r.m && r.m >= -7 * D;
            o.f1 += r.f && r.f >= -D;
            if (r.m) {
                o.mLast = max(o.mLast, r.m);
                o.early += r.m - r.first <= 120;
                o.late += r.m - r.first >= 1800;
                o.delayed += r.f && r.m > r.f;
            }
            if (r.f)
                o.fLast = max(o.fLast, r.f);
            o.first = min(o.first, r.first);
            o.last = max(o.last, r.last);
            o.ret += r.sessions > 1;
            o.one += e - b <= 4;
            o.deep += r.total >= 60;
            o.duration += r.v ? min(120, r.total / r.v) : 0;
            o.attention += w;
            o.interest += w * (1 + 2 * (r.f != 0) + 5 * (r.m != 0) + .4f * (r.sessions > 1));
            o.quality += (r.m != 0) / sqrtf(nm + 1.f);
            o.velocity += w * (r.last >= -D);
            o.globalW += wg;
            o.glIntent += wg * (1 + 2 * (r.f != 0) + 5 * (r.m != 0));
            o.glContact += wg * (r.m != 0);
            o.glRecent += wg * (r.last >= -D);
            o.rare += wg * w;
            o.near += 1.f / (1 - r.last / 3600.f);
            o.trend += 1.f / (1 - r.last / 21600.f);
            o.fresh += (1 + 3 * (r.m != 0) + 1.5f * (r.f != 0)) / (1 - r.last / 21600.f);
            o.n15 += r.last >= -900;
            o.n3 += r.last >= -3 * H;
            o.f6 += r.f && r.f >= -6 * H;
            o.rm += r.m && nm <= 2;
            o.wd += r.last >= -2 * D;
            o.quick += r.m && r.m - r.first < 240 && r.m >= -2 * D;
            if (r.last >= -21 * D)
                aud[r.i].emplace_back(j, p);
        }
    }
    vector<int> pop;
    unordered_map<int, vector<int>> local;
    for (int i = 0; i < int(a.size()); i++) {
        auto &o = a[i];
        o.norm = powf(5 + o.n, .43f);
        o.pop = log1pf(.4f * o.n6 + o.n1 + .15f * o.n7 + .02f * o.n + o.m1 * 4 + o.m7 * 1.6f +
                       o.m * .25f + o.f1 + .1f * o.f) +
                min(2.f, 6 * (o.m + .25f * o.f) / (12 + o.n));
        o.boost = log1pf(o.fresh + 4 * o.near + o.m6 * 2 + o.glIntent * .3f) +
                  min(2.f, 6 * (o.m + .25f * o.f) / (12 + o.n)) + .6f * (o.first >= -8 * H);
        pop.push_back(i);
        local[o.l].push_back(i);
        auto &v = aud[i];
        if (v.size() > 180) {
            partial_sort(v.begin(), v.begin() + 180, v.end(), [&](auto x, auto y) {
                return tie(h[x.second].last, x.first) > tie(h[y.second].last, y.first);
            });
            v.resize(180);
        }
    }
    auto order = [&](auto &v) {
        sort(v.begin(), v.end(), [&](int i, int j) {
            return a[i].pop != a[j].pop ? a[i].pop > a[j].pop : a[i].id < a[j].id;
        });
    };
    order(pop);
    for (auto &[l, v] : local)
        order(v);
    auto hottest = pop;
    partial_sort(hottest.begin(), hottest.begin() + min(120, int(pop.size())), hottest.end(),
                 [&](int i, int j) {
                     return a[i].boost != a[j].boost ? a[i].boost > a[j].boost : a[i].id < a[j].id;
                 });
    vector<Score> state(a.size());
    vector<Peer> peer(us.size());
    vector<int> pool, peers, seeds, times, allPeers;
    vector<Link> links;
    vector<Seed> profile;
    vector<Row> buf;
    auto flush = [&]() {
        if (buf.empty())
            return;
        if (fwrite(buf.data(), sizeof(Row), buf.size(), out) != buf.size())
            abort();
        nr += buf.size();
        buf.clear();
    };
    int tag = 0;
    for (auto &q : g.queries) {
        int u = q.u, anchor = product[q.a].local;
        auto &A = a[anchor];
        auto [_, b, e] = uid.count(u) ? us.at(uid.at(u)) : Slice{u, 0, 0};
        ++tag;
        pool.clear();
        peers.clear();
        seeds.clear();
        links.clear();
        profile.clear();
        seeds.push_back(anchor);
        auto touch = [&](int i) -> Score & {
            auto &s = state[i];
            if (s.tag != tag) {
                s = Score{};
                s.tag = tag;
                pool.push_back(i);
            }
            return s;
        };
        auto connect = [&](int j) -> Peer & {
            auto &r = peer[j];
            if (r.tag != tag) {
                r = Peer{};
                r.tag = tag;
                peers.push_back(j);
            }
            return r;
        };
        unordered_map<int, Place> geo, area;
        unordered_map<int, Detail> detail;
        int ta = q.t, at = -1, nm = 0, nf = 0, n1 = 0, nh = 0, nloc = 0, newM = N, newF = N,
            prevloc = 0, nret = 0, delayed = 0, favm = 0, activeFav = 0, maxT = 0, tot = 0, nv = 0,
            recent = N, session = 0;
        float typical = 0;
        int samples = 0;
        for (int p = b; p < e; p++) {
            auto &r = h[p];
            auto &o = a[r.i];
            touch(r.i).p = p;
            if (r.i == anchor) {
                at = p;
                if (cut < 0)
                    ta = r.vt;
            }
            if (p == b || (session == p - b && h[p - 1].last - r.last <= 1800))
                session++;
            nm += r.m != 0;
            nf += r.f != 0;
            n1 += r.last >= -D;
            nh += r.last >= -H;
            nloc += o.l == A.l;
            nret += r.sessions > 1;
            tot += r.total;
            nv += r.v;
            if (r.m) {
                delayed += r.m - r.first > 900;
                favm += r.f && r.f < r.m;
                if (r.m > newM) {
                    newM = r.m;
                    prevloc = o.l;
                }
            } else if (r.i != anchor) {
                maxT = max(maxT, r.total);
                activeFav += r.f != 0;
                recent = max(recent, r.last);
            }
            if (r.f)
                newF = max(newF, r.f);
            auto &v = geo[o.l];
            v.n++;
            v.m += r.m != 0;
            v.f += r.f != 0;
            v.day += r.last >= -D;
            v.last = max(v.last, r.last);
            if (p - b < 12 || r.f || r.m) {
                typical += log1pf(o.n);
                samples++;
            }
            if (r.i != anchor && seeds.size() < 6 && r.last >= -7 * D)
                seeds.push_back(r.i);
        }
        if (ta == N)
            ta = -6 * H;
        typical /= max(1, samples);
        int sm = 0, sf = 0;
        for (int p = b; p < e; p++) {
            auto &r = h[p];
            auto &o = a[r.i];
            if (p - b >= 32 && !(r.m && sm++ < 10) && !(r.f && sf++ < 8))
                continue;
            float w = (1 + 1.6f * (r.m != 0) + 1.2f * (r.f != 0) + .4f * (r.v > 1)) *
                      (.25f + .75f * expf(r.last / (4.f * D))) / o.norm;
            float w2 = (1 + .7f * (r.f != 0) + 1.2f * (r.m != 0) + .35f * (r.sessions > 1) +
                        .3f * (r.total >= 45)) /
                       sqrtf(o.n + 2);
            for (auto [j, k] : aud[r.i]) {
                if (us[j].u == u)
                    continue;
                auto &p2 = connect(j);
                auto &y = h[k];
                p2.count++;
                p2.latest = max(p2.latest, y.last);
                p2.both += (r.f || r.m) && (y.f || y.m);
                p2.common += r.m && y.m;
                float v = 1 + .6f * (y.f != 0) + .9f * (y.m != 0) + .2f * (y.sessions > 1);
                p2.base += w * v;
                p2.broad += w2 * v;
                p2.focus += w2 * v * (1 + .6f * (r.last >= -6 * H)) /
                            (1 + abs(y.last - r.last) / 259200.f) / (1 + .07f * (p - b));
            }
        }
        int nt = 0, gf = 0, gm = 0, gv = 0, gd = 0, ga = 0, gt = N, gM = N, gF = N, gpos = -1,
            gmax = 0, locM = 0, lastV = N, nextM = N, lastLoc = 0;
        int ses = 0, prev = N, depth = 0, sessionM = 0, sessionF = 0, sessionN = 0,
            anchorSession = -1;
        float topGeo = 0, sumGeo = 0;
        unordered_map<int, int> picked;
        auto me = buyer[u];
        for (int z = me.cur; z < me.e && nt < 1800; z++) {
            auto &x = ev[z];
            int t = x.t - cut;
            if (prev != N && prev - t > 1200)
                ses++, depth = 0;
            prev = t;
            depth++;
            if (ses == 0) {
                sessionM += x.e == 2;
                sessionF += x.e == 1;
                sessionN++;
            }
            auto &l = area[x.l];
            l.n++;
            l.f += x.e == 1;
            l.m += x.e == 2;
            l.last = max(l.last, t);
            l.day += t >= -D;
            float weight = (1 + 1.6f * (x.e == 1) + 5.f * (x.e == 2)) / (1 - t / (3.f * D));
            l.w += weight;
            topGeo = max(topGeo, l.w);
            sumGeo += weight;
            if (!nt) {
                gt = t;
                lastLoc = x.l;
            }
            if (x.e == 1 && gF == N)
                gF = t;
            if (x.e == 2 && gM == N) {
                gM = t;
                locM = x.l;
            }
            if (x.i == q.a && gpos < 0) {
                gpos = nt;
                anchorSession = ses;
            }
            nt++;
            gf += x.e == 1;
            gm += x.e == 2;
            gv += x.e == 0;
            ga += t >= -H;
            int dt = lastV == N ? -1 : lastV - t;
            if (!x.e)
                gd += max(0, min(180, dt));
            if (product[x.i].g == group_id) {
                int i = product[x.i].local;
                auto &d = detail[i];
                if (d.pos < 0) {
                    d.pos = nt - 1;
                    d.ses = ses;
                    d.depth = depth;
                    d.viewsSince = gv;
                    d.mpos = gm;
                    d.prev = gf;
                }
                if (!x.e && dt >= 0) {
                    if (d.dwell < 0)
                        d.dwell = dt;
                    d.total += min(180, dt);
                    d.maxd = max(d.maxd, min(300, dt));
                    d.valid += dt >= 10 && dt < 300;
                    d.late += dt >= 900;
                    d.under30 += dt < 30;
                    if (i != anchor)
                        gmax = max(gmax, d.total);
                }
                d.before += t < ta;
                d.after += t >= ta;
                d.diff += ses != d.ses;
                d.dist = min(d.dist, abs(t - ta));
                d.first = t;
                d.breaks += ses == anchorSession;
                d.live += ses == 0;
                if (x.e == 1) {
                    if (d.fpos < 0)
                        d.fpos = gf - 1;
                    d.firstFav = t;
                }
                if (nextM != N)
                    d.nextMsg = min(d.nextMsg, nextM - t);
                if (gM != N)
                    d.nearM = min(d.nearM, abs(t - gM));
            }
            if (t >= -16 * D && (nt <= 200 || x.e || x.i == q.a)) {
                auto it = picked.find(x.i);
                if (it == picked.end() &&
                    (picked.size() < 96 || (x.e && picked.size() < 128) || x.i == q.a)) {
                    picked[x.i] = profile.size();
                    profile.push_back({x.i, t, nt - 1, ses});
                    it = picked.find(x.i);
                }
                if (it != picked.end()) {
                    auto &s = profile[it->second];
                    s.intent = max(s.intent, int(x.e));
                    s.v += !x.e;
                }
            }
            if (!x.e)
                lastV = t;
            if (x.e == 2)
                nextM = t;
        }
        // Sparse graph embedding: coordinates are shared interests, with
        // inverse frequency and session weights. Compare without random projection.
        int ext = 0;
        for (int k = 0; k < int(profile.size()); k++) {
            auto &s = profile[k];
            auto &o = product[s.i];
            bool external = o.g != group_id;
            int end = o.end, begin = o.cur;
            int maxEvents = k < 16 || s.intent || s.i == q.a ? 190 : 95;
            end = min(end, begin + maxEvents);
            while (end > begin && ev[rev[end - 1]].t < cut - 16 * D)
                --end;
            int n = end - begin;
            float ic = 1 / sqrtf(3 + min(600, o.end - begin));
            float intent = 1 + .8f * (s.intent == 1) + 1.55f * (s.intent == 2) + .45f * (s.v >= 2);
            float ws = (.35f + .65f / (1 + abs(s.t - ta) / 21600.f)) *
                       (1 + .5f * (s.ses == anchorSession));
            s.w = ic * intent * ws;
            bool orig = external && s.t >= -10 * D && ext < 28 && (s.step < 38 || s.intent);
            if (orig)
                ext++;
            float old = (1 + .9f * (s.intent == 1) + 2.f * (s.intent == 2)) /
                        (1 + abs(s.t - ta) / 86400.f) / sqrtf(min(n, 110) + 3);
            for (int z = begin; z < end; z++) {
                int ix = rev[z];
                auto &y = ev[ix];
                if (y.u == u)
                    continue;
                auto it = uid.find(y.u);
                if (it == uid.end())
                    continue;
                auto &p = connect(it->second);
                if (p.lastKey == k)
                    continue;
                p.lastKey = k;
                int t = y.t - cut, lag = abs(t - s.t);
                if (orig && z < begin + 110 && t >= -10 * D) {
                    p.ext++;
                    p.ematch += s.intent && y.e;
                    p.cross +=
                        old * (1 + .6f * (y.e == 1) + 1.4f * (y.e == 2)) / (1 + lag / 259200.f);
                    if (p.et == N || abs(t - ta) < abs(p.et - ta))
                        p.et = t;
                }
                float val =
                    s.w * (1 + .6f * (y.e == 1) + 1.35f * (y.e == 2)) / (1 + lag / 432000.f);
                p.commonAll++;
                p.closest = min(p.closest, lag);
                p.strong += s.intent != 0 && y.e != 0;
                p.recentAll += s.ses == anchorSession;
                p.global += val;
                p.now += val * (s.ses == anchorSession);
                p.narrow += val / (1 + lag / 3600.f);
                p.important += val * (s.intent > 0);
                p.match += ic;
                links.push_back({t, ix, k, p.lastEdge, val});
                p.lastEdge = links.size() - 1;
            }
        }
        for (int seed : seeds)
            for (auto [j, k] : aud[seed]) {
                auto &other = us[j];
                if (other.u == u)
                    continue;
                auto &src = h[k];
                float w = (seed == anchor ? 1 : .6f) * expf(src.last / (12.f * D)) /
                          logf(3 + other.e - other.b);
                for (int z = max(k - 15, other.b); z < min(k + 16, other.e); z++) {
                    auto &r = h[z];
                    if (r.i == anchor || r.i == seed)
                        continue;
                    int dt = abs(r.last - src.last);
                    if (dt > 7 * D)
                        continue;
                    auto &s = touch(r.i);
                    float v = w / (1 + dt / 7200.f);
                    s.edge += v;
                    s.adj += v * (dt < 300);
                    s.adjm += v * (r.m != 0);
                    s.adjf += v * (r.f != 0);
                    if (seed == anchor) {
                        s.anchorEdge += v;
                        s.anchor++;
                    }
                }
            }
        for (int j : peers) {
            auto &p = peer[j];
            auto &op = buyer[us[j].u];
            float w = 1 / sqrtf(6 + us[j].e - us[j].b);
            p.base *= w;
            p.focus *= w;
            p.broad *= w;
            p.cross *= w;
            float norm = 1 / sqrtf(12 + min(1800, op.e - op.cur));
            p.jac = (p.global + .45f * p.now + .45f * p.narrow) * norm;
            p.sim = p.base + .7f * p.focus + .85f * p.cross;
        }
        auto cmp1 = [&](int i, int j) {
            return peer[i].sim != peer[j].sim ? peer[i].sim > peer[j].sim
                                              : buyer[us[i].u].id > buyer[us[j].u].id;
        };
        auto cmp2 = [&](int i, int j) {
            return peer[i].jac != peer[j].jac ? peer[i].jac > peer[j].jac : cmp1(i, j);
        };
        int np = min(130, int(peers.size()));
        partial_sort(peers.begin(), peers.begin() + np, peers.end(), cmp1);
        int limit2 = min(int(peers.size()), np + 100);
        partial_sort(peers.begin() + np, peers.begin() + limit2, peers.end(), cmp2);
        for (int j = 0; j < limit2; j++) {
            auto &p = peer[peers[j]];
            auto &other = us[peers[j]];
            if (j >= np && p.jac <= 0)
                continue;
            float prior = 1 / sqrtf(4 + other.e - other.b);
            int end = min(other.e, other.b + 200), more = 0, near = 0;
            times.clear();
            for (int z = other.b; z < end; z++) {
                auto &s = state[h[z].i];
                if (s.tag == tag && s.p >= 0)
                    times.push_back(z);
            }
            for (int z = other.b; z < end; z++) {
                auto &r = h[z];
                if (z >= other.b + (j < 50   ? 64
                                    : j < np ? 32
                                             : 42) &&
                    ((!r.m && !r.f) || more++ >= 14))
                    continue;
                auto &s = touch(r.i);
                float act = 1 + 2.f * (r.m != 0) + .65f * (r.f != 0) + .2f * (r.sessions > 1);
                if (p.ext) {
                    int dt = abs(r.last - p.et);
                    float v = 1 / (1 + dt / 900.f), w = p.cross * p.cross * act * (.14f + v);
                    s.ne++;
                    s.xe += dt < 600;
                    s.extgap = min(s.extgap, dt);
                    s.external += w;
                    s.exBest = max(s.exBest, w);
                    s.exMany += w * (p.ext > 1);
                    s.exDirect += w * v;
                    s.exOnly += w * (p.count == 0);
                    s.exIntent += w * p.ematch;
                }
                // A shared edge to the candidate itself is not evidence of another connection.
                if (p.commonAll > (s.p >= 0)) {
                    int closest = -1, dt = INT_MAX, steps = INT_MAX;
                    float own = 0;
                    for (int ix = p.lastEdge; ix >= 0; ix = links[ix].next) {
                        auto &x = links[ix];
                        if (profile[x.seed].i == g.items[r.i]) {
                            own = x.strength;
                            continue;
                        }
                        int gap = abs(r.last - x.time);
                        if (gap < dt) {
                            dt = gap;
                            closest = ix;
                        }
                        steps = min(steps, abs(r.idx - x.step));
                    }
                    if (closest >= 0) {
                        auto &match = links[closest];
                        auto &seed = profile[match.seed];
                        int n = p.commonAll - (own > 0);
                        float sim = max(0.f, p.jac * (1 - own / (p.global + .00001f)));
                        float base = sim * sim;
                        float d = 1 / (1 + dt / 600.f), mw = 1 / (1 + steps * .3f),
                              t = 1 / (1 - r.last / 259200.f);
                        float z1 = base * act * (.13f + .55f * d + .32f * mw) * (.4f + .6f * t);
                        s.total++;
                        s.hits += dt < 1200;
                        s.bestGap = min(s.bestGap, dt);
                        s.bestStep = min(s.bestStep, steps);
                        s.bestRank = min(s.bestRank, j);
                        s.peerLast = max(s.peerLast, r.last);
                        s.peakN = max(s.peakN, n);
                        s.active += r.last >= -D;
                        s.peakIntent = max(s.peakIntent, p.strong);
                        s.nearest = max(s.nearest, seed.t);
                        s.common += n >= 2;
                        s.messages += r.m != 0;
                        s.intentN += p.strong > 0;
                        s.peerFav += r.f != 0;
                        s.closeNow += p.closest < 1800;
                        s.fromCurrent += seed.ses == anchorSession;
                        s.walk += z1;
                        s.session += z1 * (seed.ses == anchorSession);
                        s.lastWalk += z1 / (1 + abs(ta - seed.t) / 1200.f);
                        s.seq += base * mw * act;
                        s.intentWalk += base * act;
                        s.rareWalk += prior * d * act;
                        s.shared += d * min(n, 12);
                        s.maxW = max(s.maxW, z1);
                        s.peakW = max(s.peakW, sim);
                        s.repeat += z1 * (r.sessions > 1);
                        s.fromFav += z1 * (seed.intent == 1);
                        s.fromMsg += z1 * (seed.intent == 2);
                        s.twoway += z1 * p.strong;
                        s.aligned += z1 * p.narrow;
                        s.directed += z1 * (r.last > match.time);
                        s.dense += z1 * (n > 1);
                        s.priorW += sim * act * d;
                        s.fromOther += z1 * (product[seed.i].g != group_id);
                        s.days += z1 * t;
                        s.otherWeight += z1 * p.important;
                        s.temporal += z1 / (1 + abs((r.last - match.time) - (0 - seed.t)) / 3600.f);
                        s.nearAnchor += z1 * (seed.i == q.a);
                        s.hot += z1 * (r.last > ta);
                        s.activity += prior * min(n, 10) * d;
                        s.within += sim * d * (seed.ses == anchorSession);
                        s.fast += z1 * (dt < 120);
                        s.firstSeen += z1 * (r.first > match.time);
                    }
                }
                if (j >= np)
                    continue;
                while (near < int(times.size()) && times[near] < z)
                    near++;
                int left = near - 1, right = near;
                if (right < int(times.size()) && times[right] == z)
                    right++;
                int dt = 1 << 27;
                if (left >= 0)
                    dt = min(dt, h[times[left]].last - r.last);
                if (right < int(times.size()))
                    dt = min(dt, r.last - h[times[right]].last);
                if (p.count > (s.p >= 0)) {
                    float w = p.broad * p.broad / (1 - r.last / (6.f * D)),
                          v = 1 / (1 + dt / 1800.f);
                    s.other++;
                    s.strong += r.m || r.f;
                    s.near += dt < 600;
                    s.gap = min(s.gap, dt);
                    s.last = max(s.last, r.last);
                    s.wide += w;
                    s.intent += w * act;
                    s.direct += w * v * act;
                    s.focused += p.focus * p.focus * v * act;
                    s.support += prior;
                    s.rare += prior * (1 + .5f * (r.f != 0) + 1.f * (r.m != 0));
                    s.rareClose += prior * min(8, p.count - (s.p >= 0)) * v;
                    s.exact += w * p.both;
                    s.after +=
                        w * v * (right < int(times.size()) && dt == r.last - h[times[right]].last);
                    s.unique += v / (1 + p.count);
                    s.co += v * (p.count >= 2);
                }
                float w = p.sim * p.sim * (.15f + .85f * expf(r.last / (5.f * D)));
                s.num++;
                s.peak = max(s.peak, w);
                s.affinity += w;
                s.contact += w * (r.m != 0);
                s.like += w * (r.f != 0);
                s.repeated += w * (r.v > 1);
                s.match += w * p.common;
                s.fresh += w * (r.last >= -D);
                s.maxcnt = max(s.maxcnt, p.count);
                s.multi += p.count > 1;
            }
        }
        // The per-buyer history covers the whole group, including previous contacts.
        auto eligible = [&](int i) { return i != anchor && (state[i].p < 0 || !h[state[i].p].m); };
        auto add = [&](auto &v, int n) {
            for (int i : v) {
                touch(i);
                if (eligible(i) && !--n)
                    break;
            }
        };
        add(pop, 180);
        if (local[A.l].size() < pop.size())
            add(local[A.l], 85);
        if (gM != N && locM != A.l && local.count(locM))
            add(local[locM], 45);
        for (int j = 0; j < min(120, int(hottest.size())); j++)
            touch(hottest[j]);
        pool.erase(remove_if(pool.begin(), pool.end(), [&](int i) { return !eligible(i); }),
                   pool.end());
        float peak = np ? peer[peers[0]].sim : 0, best = 0, bx = 0, br = 0, bs = 0, ba = 0, bp = 0,
              bw = 0, bn = 0, bg = 0, bp2 = 0, bt = 0, bss = 0;
        for (int i : pool) {
            auto &s = state[i];
            auto &o = a[i];
            s.rel = (s.direct + .8f * s.focused + .3f * s.intent) / o.norm;
            s.spec = (s.rareClose + .35f * s.rare) / (.8f + o.attention);
            br = max(br, s.rel);
            bs = max(bs, s.spec);
            bx = max(bx, s.external / o.norm);
            ba = max(ba, s.affinity);
            bp = max(bp, o.pop);
            bw = max(bw, s.support);
            bn = max(bn, float(s.num));
            s.newScore = (s.walk + .55f * s.session + .2f * s.lastWalk + .2f * s.dense) / o.norm;
            bg = max(bg, s.newScore);
            bp2 = max(bp2, s.maxW);
            bt = max(bt, s.activity / (.7f + o.attention));
            bss = max(bss, s.within);
        }
        for (int i : pool) {
            auto &s = state[i];
            auto &o = a[i];
            float pers = 0, loc = 0;
            if (s.p >= 0) {
                auto &r = h[s.p];
                pers = 2.5f + 4 * expf(r.last / 86400.f) + 2 * (r.f != 0) + log1pf(r.v);
            }
            if (geo.count(o.l)) {
                auto &v = geo[o.l];
                loc = 1.1f * sqrtf(float(v.n) / max(1, e - b)) + .55f * (v.m > 0);
            }
            s.cf = log1pf(6 * (s.affinity + 2 * s.contact + s.like + .4f * s.repeated) /
                          (o.norm * (.01f + peak * peak)));
            s.prior =
                .76f * o.pop + .8f * (o.l == A.l) + loc + 1.22f * pers +
                2.45f * log1pf(10 * (s.edge + s.anchorEdge + 2 * s.adjm + .6f * s.adjf) / o.norm) +
                2.05f * s.cf + .5f * (o.last >= -D) + .6f * (o.first >= -D) +
                .6f * (o.last >= -3 * H);
            float bonus = 1.35f * log1pf(10 * s.rel / (br + .005f)) +
                          1.4f * log1pf(5 * s.spec / (bs + .12f)) + .65f * log1pf(s.near);
            s.pre =
                s.p < 0 ? .82f * s.prior + bonus : s.prior + .25f * bonus + .7f * (h[s.p].f != 0);
            s.pre += .55f * (o.first >= -8 * H) + .5f * log1pf(16 * (o.m + .4f) / (o.n + 8));
            if (area.count(o.l)) {
                auto &v = area[o.l];
                s.pre += .7f * sqrtf(v.w / (topGeo + .1f)) + .55f * (v.m > 0);
            }
            s.pre += 1.8f * log1pf(10 * s.external / (o.norm * (.0007f + bx))) + .6f * log1pf(s.xe);
            s.oldScore = s.pre;
            float graph = 1.65f * log1pf(12 * s.newScore / (bg + .0003f)) +
                          1.25f * log1pf(10 * s.activity / ((.7f + o.attention) * (bt + .05f))) +
                          .75f * log1pf(s.hits) + .8f * log1pf(10 * s.within / (.015f + bss));
            float trend = .52f * o.boost + .6f * (o.last >= -H) + .6f * (o.first > ta) +
                          .65f * log1pf((o.m7 + .1f) * 12 / (o.n7 + 4));
            if (s.p < 0)
                s.pre = .62f * s.pre + graph + trend;
            else
                s.pre = .88f * s.pre + .28f * graph + .45f * trend + 1.f * (h[s.p].f != 0) +
                        .7f * (h[s.p].last >= -D);
            best = max(best, s.pre);
        }
        int limit = min(keep, int(pool.size()));
        partial_sort(pool.begin(), pool.begin() + limit, pool.end(), [&](int i, int j) {
            return state[i].pre != state[j].pre ? state[i].pre > state[j].pre : a[i].id < a[j].id;
        });
        Touch ha = at >= 0 ? h[at] : Touch{anchor, 0, 0};
        for (int rank = 0; rank < limit; rank++) {
            int i = pool[rank];
            auto &o = a[i];
            auto &s = state[i];
            int p = s.p;
            Touch r = p >= 0 ? h[p] : Touch{i, N, N};
            Place l = geo.count(o.l) ? geo[o.l] : Place{},
                  gl = area.count(o.l) ? area[o.l] : Place{};
            Detail d = detail.count(i) ? detail[i] : Detail{};
            int fr = -1;
            if (r.f) {
                fr = 0;
                for (int z = b; z < e; z++)
                    fr += h[z].f && h[z].f > r.f;
            }
            Row row{q.k,
                    o.id,
                    binary_search(q.goal.begin(), q.goal.end(), o.id),
                    int(q.goal.size()),
                    buyer[u].id,
                    A.id,
                    {}};
            int k = 0;
#define PUT(v) row.x[k++] = float(v)
            PUT(o.n);
            PUT(o.n1);
            PUT(o.n6);
            PUT(o.n7);
            PUT(o.nhr);
            PUT(o.v);
            PUT(o.f);
            PUT(o.f1);
            PUT(o.m);
            PUT(o.m1);
            PUT(o.m7);
            PUT(o.m6);
            PUT(o.ret);
            PUT(o.deep);
            PUT(o.one);
            PUT(o.first);
            PUT(o.last);
            PUT(o.mLast);
            PUT(o.fLast);
            PUT(o.early);
            PUT(o.late);
            PUT(o.delayed);
            PUT(o.pop);
            PUT(o.attention);
            PUT(o.interest);
            PUT(o.quality);
            PUT(o.duration);
            PUT(o.velocity);
            PUT((o.m + .5f) / (10 + o.n));
            PUT((o.f + 1.f) / (10 + o.n));
            PUT((o.n1 + 1.f) / (o.n7 + 4));
            PUT((o.m7 + .3f) / (o.n7 + 6));
            PUT((o.n6 + 1.f) / (o.n1 + 4));
            PUT((o.v + 1.f) / (o.n + 1));
            PUT((o.ret + .5f) / (o.n + 5));
            PUT(o.duration / (o.n + .5f));
            PUT((o.n6 + .1f) / (.5f + min(6.f, -o.first / 3600.f)));
            PUT(o.attention / (o.n + .1f));
            PUT((o.one + .25f) / (o.n + 2));
            PUT(o.quality / (o.n + 4.f));
            PUT(o.velocity / (o.attention + .1f));
            PUT((o.deep + .4f) / (o.n + 1));
            PUT((o.early + .2f) / (o.n + 5));
            PUT((o.f + .1f) / (1 + o.m));
            PUT(o.l == A.l);
            PUT(o.first - ta);
            PUT(o.first - A.first);
            PUT(o.n ? o.last - ta : N);
            PUT(rank);
            PUT(s.pre);
            PUT(best - s.pre);
            PUT(s.prior);
            PUT(o.pop - bp);
            PUT(s.cf);
            PUT(s.affinity);
            PUT(s.contact);
            PUT(s.like);
            PUT(s.repeated);
            PUT(s.peak);
            PUT(s.num);
            PUT(s.maxcnt);
            PUT(s.match);
            PUT(s.multi);
            PUT(s.fresh);
            PUT(s.affinity / o.norm);
            PUT(s.affinity / (.01f + peak * peak));
            PUT(s.contact / (.00001f + s.affinity));
            PUT(s.affinity / (o.n + 1.f));
            PUT(peak);
            PUT(s.affinity / (ba + .0001f));
            PUT(s.num / (bn + 1));
            PUT(s.adj);
            PUT(s.edge);
            PUT(s.anchorEdge);
            PUT(s.anchor);
            PUT(s.adjm);
            PUT(s.adjf);
            PUT(s.edge / o.norm);
            PUT(s.adj / (s.edge + .0001f));
            PUT(s.wide);
            PUT(s.intent);
            PUT(s.direct);
            PUT(s.focused);
            PUT(s.rare);
            PUT(s.rareClose);
            PUT(s.support);
            PUT(s.other);
            PUT(s.strong);
            PUT(s.near);
            PUT(s.gap);
            PUT(s.last);
            PUT(s.exact);
            PUT(s.after);
            PUT(s.unique);
            PUT(s.co);
            PUT(s.support / (o.attention + .6f));
            PUT(s.other / (o.n + 3.f));
            PUT(s.spec);
            PUT(s.rel);
            PUT(s.rel / (br + .0001f));
            PUT(s.spec / (bs + .0001f));
            PUT(s.support / (bw + .1f));
            PUT(s.last > N ? o.last - s.last : N);
            PUT(s.external);
            PUT(s.external / (o.norm * (.0001f + bx)));
            PUT(s.external / (1e-6f + s.affinity));
            PUT(s.exBest);
            PUT(s.exMany);
            PUT(s.exOnly);
            PUT(s.exDirect);
            PUT(s.exIntent);
            PUT(s.xe);
            PUT(s.extgap);
            PUT(s.ne);
            PUT(s.ne / (o.n + 2.f));
            PUT(ext);
            PUT(p >= 0);
            PUT(r.v);
            PUT(r.last);
            PUT(r.first);
            PUT(r.f ? r.f : N);
            PUT(p >= 0 ? p - b : -1);
            PUT(p >= 0 ? r.last - ta : N);
            PUT(r.vt);
            PUT(r.prev);
            PUT(r.dwell);
            PUT(r.total);
            PUT(r.sessions);
            PUT(p >= 0 ? r.last - r.first : -1);
            PUT(r.f ? r.last - r.f : -1);
            PUT(r.f ? r.f - r.first : -1);
            PUT(fr);
            PUT(r.f && r.f == newF);
            PUT(p < 0 || newM == N ? N : r.last - newM);
            PUT(r.v / (r.sessions + .1f));
            PUT(r.pause);
            PUT(r.best);
            PUT(r.total / (maxT + 1.f));
            PUT(p < 0 ? N : r.last - recent);
            PUT(p >= 0 && p - b < session);
            PUT(r.total * (1.f + nv) / ((r.v + .1f) * (1.f + tot)));
            PUT(r.sessions / (nret + 1.f));
            PUT(r.live);
            PUT(r.tail);
            PUT(e - b);
            PUT(nm);
            PUT(nf);
            PUT(n1);
            PUT(nloc);
            PUT(ta);
            PUT(A.n);
            PUT(A.m);
            PUT(A.f);
            PUT(ha.v);
            PUT(ha.m != 0);
            PUT(ha.f != 0);
            PUT(a.size());
            PUT(local[A.l].size());
            PUT(newM);
            PUT(newF);
            PUT(favm);
            PUT(nret);
            PUT(nh);
            PUT(nm / (.5f + e - b));
            PUT(nf / (.5f + e - b));
            PUT(activeFav);
            PUT(delayed);
            PUT(delayed / (nm + .2f));
            PUT(session);
            PUT(typical);
            PUT(fabs(log1pf(o.n) - typical));
            PUT(l.n);
            PUT(l.f);
            PUT(l.m);
            PUT(l.day);
            PUT(l.last);
            PUT((l.n + .01f) / (e - b + .1f));
            PUT(newM != N && prevloc == o.l);
            PUT((l.m + .1f) / (nm + .5f));
            PUT(l.n / (nloc + 1.f));
            PUT(nt);
            PUT(gf);
            PUT(gm);
            PUT(gd / (gv + .1f));
            PUT(gm / (gv + 2.f));
            PUT(gf / (gv + 2.f));
            PUT(nm / (gm + .5f));
            PUT((e - b) / (gv + .1f));
            PUT(ga);
            PUT(gt);
            PUT(gM);
            PUT(gF);
            PUT(gpos);
            PUT(gt == N ? N : gt - ta);
            PUT(gl.n);
            PUT(gl.f);
            PUT(gl.m);
            PUT(gl.day);
            PUT(gl.last);
            PUT(gl.w);
            PUT(gl.w / (topGeo + .01f));
            PUT(gl.w / (sumGeo + .01f));
            PUT(gl.n - l.n);
            PUT(gl.m - l.m);
            PUT(gl.m / (gm + .5f));
            PUT(gM != N && locM == o.l);
            PUT(gt != N && lastLoc == o.l);
            PUT(area.size());
            PUT(d.total);
            PUT(d.maxd);
            PUT(d.total / (gmax + 1.f));
            PUT(d.dwell);
            PUT(d.valid);
            PUT(d.late);
            PUT(d.total * (gv + 1.f) / ((gd + 2.f) * (r.v + .5f)));
            PUT(r.total - d.total);
            PUT(d.pos);
            PUT(d.fpos);
            PUT(d.nextMsg);
            PUT(p >= 0 ? d.pos - gpos : N);
            PUT(p >= 0 && gt != N ? gt - r.last : N);
            PUT(p >= 0 && gM != N ? r.last - gM : N);
            PUT(p >= 0 && gF != N ? r.last - gF : N);
            PUT(o.first > ta ? (o.n + o.m * 2.f) / (1.f - o.first / 600.f) : 0);
            PUT(o.first > recent);
            PUT(o.last > ta);
            PUT(o.globalW);
            PUT(o.glIntent);
            PUT(o.glContact);
            PUT(o.glRecent);
            PUT(o.rare);
            PUT(o.near);
            PUT(o.trend);
            PUT(o.boost);
            PUT(o.fresh);
            PUT(o.quick);
            PUT(o.n15);
            PUT(o.n3);
            PUT(o.f6);
            PUT(o.rm);
            PUT(o.wd);
            PUT(o.glContact / (o.globalW + .5f));
            PUT(o.glIntent / (o.globalW + .25f));
            PUT(o.glRecent / (o.globalW + .2f));
            PUT(o.globalW / (o.n + .1f));
            PUT(o.near / (o.trend + .3f));
            PUT(o.trend / (o.n + .2f));
            PUT((o.n1 + .5f) / (o.wd + 1.f));
            PUT(o.rm / (o.m + .1f));
            PUT(o.fresh / (o.trend + .3f));
            PUT(s.walk);
            PUT(s.session);
            PUT(s.lastWalk);
            PUT(s.seq);
            PUT(s.intentWalk);
            PUT(s.rareWalk);
            PUT(s.shared);
            PUT(s.maxW);
            PUT(s.peakW);
            PUT(s.repeat);
            PUT(s.fromFav);
            PUT(s.fromMsg);
            PUT(s.twoway);
            PUT(s.aligned);
            PUT(s.directed);
            PUT(s.dense);
            PUT(s.priorW);
            PUT(s.fromOther);
            PUT(s.days);
            PUT(s.otherWeight);
            PUT(s.temporal);
            PUT(s.nearAnchor);
            PUT(s.hot);
            PUT(s.activity);
            PUT(s.within);
            PUT(s.fast);
            PUT(s.firstSeen);
            PUT(s.bestRank);
            PUT(s.bestGap);
            PUT(s.bestStep);
            PUT(s.hits);
            PUT(s.total);
            PUT(s.active);
            PUT(s.common);
            PUT(s.peakN);
            PUT(s.peerLast);
            PUT(s.nearest);
            PUT(s.fromCurrent);
            PUT(s.messages);
            PUT(s.intentN);
            PUT(s.peerFav);
            PUT(s.peakIntent);
            PUT(s.closeNow);
            PUT(s.newScore);
            PUT(s.oldScore);
            PUT(s.newScore / (bg + .0001f));
            PUT(s.maxW / (bp2 + .0001f));
            PUT(s.activity / (.7f + o.attention));
            PUT(s.activity / ((.7f + o.attention) * (bt + .05f)));
            PUT(s.within / (bss + .01f));
            PUT(s.walk / (o.globalW + .35f));
            PUT(s.total / (o.n + 1.f));
            PUT(s.active / (o.n1 + 1.f));
            PUT(s.hits / (s.total + .2f));
            PUT(s.session / (s.walk + .0001f));
            PUT(s.fromOther / (s.walk + .0001f));
            PUT(s.dense / (s.walk + .0001f));
            PUT(s.priorW / (o.globalW + .35f));
            PUT(s.rareWalk / (o.attention + .1f));
            PUT(s.messages / (o.m + .7f));
            PUT(s.active / (s.total + .1f));
            PUT(s.total / (o.globalW + .5f));
            PUT(d.ses);
            PUT(d.before);
            PUT(d.after);
            PUT(d.diff);
            PUT(d.dist);
            PUT(d.depth);
            PUT(d.breaks);
            PUT(d.prev);
            PUT(d.under30);
            PUT(d.viewsSince);
            PUT(d.live);
            PUT(d.nearM);
            PUT(d.mpos);
            PUT(d.firstFav);
            PUT(ses);
            PUT(sessionN);
            PUT(sessionM);
            PUT(sessionF);
            PUT(anchorSession);
            PUT(d.ses == anchorSession);
            PUT(d.pos >= 0 ? d.pos / (sessionN + .1f) : -1);
            PUT(d.total / (sessionN + 1.f));
            PUT(nt / (ses + 1.f));
            PUT(profile.size());
            PUT(peers.size());
#undef PUT
            assert(k == F);
            buf.push_back(row);
        }
        if (!limit)
            buf.push_back({q.k, A.id, -1, int(q.goal.size()), buyer[u].id, A.id, {}});
        if (buf.size() >= 2000)
            flush();
    }
    flush();
}
int main(int argc, char **argv) {
    if (argc != 6)
        return 1;
    dir = argv[1];
    int low = stoi(argv[2]), high = stoi(argv[3]);
    keep = stoi(argv[5]);
    if (high < low || high > 0 || (low < 0 && high == 0))
        return 2;
    omp_set_num_threads(stoi(argv[4]));
    prepare(low == 0);
    for (int day = low; day <= high; day++) {
        auto gs = build(day * D, getenv("EXTRA") != nullptr);
        vector<int> order(gs.size());
        iota(order.begin(), order.end(), 0);
        sort(order.begin(), order.end(),
             [&](int i, int j) { return gs[i].events.size() > gs[j].events.size(); });
        FILE *out = day ? fopen((dir + "/" + to_string(day) + ".rows").c_str(), "wb") : stdout;
        if (!out)
            throw runtime_error("output");
        nr = 0;
#pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < int(gs.size()); i++) {
            int j = order[i];
            process(j, gs[j], day * D, out);
            Group tmp;
            swap(gs[j], tmp);
        }
        if (day)
            fclose(out);
        else
            fflush(out);
        cerr << "done " << day << " " << nr << " rows" << endl;
    }
}
