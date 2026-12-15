#include <bits/stdc++.h>
#include <omp.h>
#include <parallel/algorithm>
using namespace std;
constexpr int H = 3600, D = 86400, N = INT_MIN;
string dir;
template <typename T, typename F> void scan(string path, F f) {
    ifstream in(path, ios::binary);
    if (!in)
        throw runtime_error(path);
    vector<T> b(1 << 16);
    while (in.read((char *)b.data(), sizeof(T) * b.size()) || in.gcount()) {
        if (in.gcount() % sizeof(T))
            throw runtime_error("truncated file");
        for (int k = 0; k < int(in.gcount() / sizeof(T)); k++)
            f(b[k]);
    }
}
struct Raw {
    int u, i, t, e, m, r, l;
};
struct Event {
    int u, i, t;
    unsigned short g, l;
    unsigned char e;
};
struct Product {
    int id, start = 0, end = 0, cur = 0, g = -1, l = -1, local = -1;
};
struct User {
    int id, b = 0, e = 0, cur = 0;
};
struct Query {
    int u, a, k, t;
    vector<int> goal;
};
struct Group {
    vector<int> items, events;
    vector<Query> queries;
};
vector<Event> ev;
vector<Product> product;
vector<User> buyer;
vector<int> rev;
vector<int> byitem(1 << 25, -1), byuser(1 << 22, -1);
map<pair<int, int>, int> groups;
unordered_map<int, int> places;
int place(int l) {
    int j = places.emplace(l, places.size()).first->second;
    assert(j < 65535);
    return j;
}
int group(int m, int r) {
    if (r == N)
        return 65535;
    int j = groups.emplace(make_pair(m, r), groups.size()).first->second;
    assert(j < 65535);
    return j;
}
template <typename T> int code(int id, vector<T> &meta, vector<int> &keys) {
    unsigned mask = keys.size() - 1, j = (unsigned(id) * 2654435761u) & mask;
    while (keys[j] >= 0 && meta[keys[j]].id != id)
        j = (j + 1) & mask;
    if (keys[j] < 0) {
        if (meta.size() > 0.86 * keys.size())
            throw runtime_error("increase index");
        keys[j] = meta.size();
        meta.push_back({id});
    }
    return keys[j];
}
int item(int id) { return code(id, product, byitem); }
int user(int id) { return code(id, buyer, byuser); }
void prepare(bool test) {
    string path = dir + "/events.bin";
    ev.reserve(filesystem::file_size(path) / sizeof(Raw));
    product.reserve(test ? 24000000 : 11000000);
    buyer.reserve(2500000);
    scan<Raw>(path, [](Raw x) {
        if (x.t >= 0)
            return;
        int i = item(x.i);
        product[i].end++;
        ev.push_back({user(x.u), i, x.t, (unsigned short)group(x.m, x.r),
                      (unsigned short)place(x.l), (unsigned char)x.e});
    });
    __gnu_parallel::sort(ev.begin(), ev.end(), [](auto &a, auto &b) {
        return tie(a.u, a.t, a.e, product[a.i].id, a.l) > tie(b.u, b.t, b.e, product[b.i].id, b.l);
    });
    int start = 0;
    for (auto &o : product) {
        int n = o.end;
        o.start = o.end = start;
        start += n;
    }
    rev.resize(ev.size());
    for (int p = 0; p < int(ev.size()); p++) {
        auto &x = ev[p];
        auto &u = buyer[x.u];
        if (p == 0 || x.u != ev[p - 1].u)
            u.b = p;
        u.e = p + 1;
        auto &o = product[x.i];
        rev[o.end++] = p;
    }
#pragma omp parallel for schedule(dynamic, 16384)
    for (int i = 0; i < int(product.size()); i++) {
        auto &o = product[i];
        sort(rev.begin() + o.start, rev.begin() + o.end, [](int i, int j) {
            auto &a = ev[i], &b = ev[j];
            return tie(a.t, a.e, buyer[a.u].id) > tie(b.t, b.e, buyer[b.u].id);
        });
    }
    if (test)
        scan<array<int, 4>>(dir + "/catalog.bin", [](auto x) {
            auto &o = product[item(x[0])];
            o.g = group(x[1], x[2]);
            o.l = place(x[3]);
        });
    cerr << "Events " << ev.size() << " products " << product.size() << " users " << buyer.size()
         << endl;
}
vector<Group> build(int cut, bool extra) {
    int nq = 0;
    // Each cursor skips the boundary event and all events after it.
    for (auto &u : buyer) {
        u.cur = u.b;
        while (u.cur < u.e && ev[u.cur].t >= cut)
            u.cur++;
    }
    vector<Group> gs(groups.size());
    for (auto &o : product) {
        o.cur = o.start;
        o.local = -1;
        // Historical cuts use the most recent metadata visible at that time.
        if (cut) {
            o.g = -1;
            while (o.cur < o.end && ev[rev[o.cur]].t >= cut)
                o.cur++;
            if (o.cur < o.end) {
                auto &x = ev[rev[o.cur]];
                o.g = x.g;
                o.l = x.l;
            }
        }
    }
    auto lookup = [&](int u, int a, int t, int y) {
        int i = item(a), j = user(u);
        auto &o = product[i];
        assert(o.g >= 0 && o.g < int(gs.size()));
        auto &qs = gs[o.g].queries;
        if (!cut || qs.empty() || qs.back().u != j || qs.back().a != i)
            qs.push_back({j, i, nq++, t, {}});
        if (cut)
            qs.back().goal.push_back(y);
    };
    if (!cut)
        scan<array<int, 3>>(dir + (extra ? "/requests_extra.bin" : "/requests.bin"), [&](auto x) {
            assert(x[2] < 0);
            lookup(x[0], x[1], x[2], 0);
        });
    else
        scan<array<int, 6>>(dir + "/goals.bin", [&](auto x) {
            if (x[3] * D == cut)
                lookup(x[0], x[1], N, x[2]);
        });
    for (int i = 0; i < int(product.size()); i++) {
        auto &o = product[i];
        if (o.g < 0 || o.g >= int(gs.size()) || gs[o.g].queries.empty())
            continue;
        o.local = gs[o.g].items.size();
        gs[o.g].items.push_back(i);
    }
    for (int p = 0; p < int(ev.size()); p++) {
        auto &x = ev[p];
        if (x.t >= cut)
            continue;
        auto &o = product[x.i];
        if (o.local >= 0)
            gs[o.g].events.push_back(p);
    }
    cerr << "day " << cut / D << " queries " << nq << endl;
    return gs;
}
