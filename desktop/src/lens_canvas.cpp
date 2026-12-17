#include "lens_canvas.h"

#include <QFont>
#include <QHoverEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
constexpr double kPi = 3.14159265358979323846;

const QColor kSelfColors[9] = {
    QColor("#38bdf8"), // S0 cyan (Calliope)
    QColor("#f472b6"), // S1 pink (Clio)
    QColor("#fbbf24"), // S2 amber (Urania)
    QColor("#34d399"), // S3 emerald (Polyhymnia)
    QColor("#a78bfa"), // S4 violet (Erato)
    QColor("#fb923c"), // S5 orange (Thalia)
    QColor("#2dd4bf"), // S6 teal (Melpomene)
    QColor("#f87171"), // S7 coral (Euterpe)
    QColor("#e879f9"), // S8 orchid (Terpsichore)
};

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3 rot3(const Vec3 &v, double yaw, double pitch) {
    const double sy = std::sin(yaw), cy = std::cos(yaw);
    const double yx = v.x * cy - v.z * sy;
    const double yy = v.y;
    const double yz = v.x * sy + v.z * cy;
    const double sx = std::sin(pitch), cx = std::cos(pitch);
    return {yx, yy * cx - yz * sx, yy * sx + yz * cx};
}

inline bool proj3(double cx, double cy, double rad, const Vec3 &p, QPointF &out, double &depthOut) {
    const double depth = p.z + 3.1;
    if (depth <= 0.25)
        return false;
    const double scale = (rad * 2.45) / depth;
    out = QPointF(cx + p.x * scale, cy - p.y * scale);
    depthOut = depth;
    return true;
}

} // namespace

StrandLensCanvas::StrandLensCanvas(QQuickItem *parent) : QQuickPaintedItem(parent) {
    setAntialiasing(true);
    setOpaquePainting(true);
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton);

    m_timer.setInterval(33); // ~30 FPS smooth 3D orbit
    connect(&m_timer, &QTimer::timeout, this, [this] {
        if (!isVisible() || m_mode != "surprisal_sphere" || !m_autoOrbit || m_dragging)
            return;
        m_yaw += 0.0065;
        if (m_yaw > 2.0 * kPi)
            m_yaw -= 2.0 * kPi;
        update();
    });
    m_timer.start();
}

void StrandLensCanvas::setTraceData(const QVariantMap &v) {
    m_trace = v;
    m_hoverTok = -1;
    emit dataChanged();
    update();
}

void StrandLensCanvas::setLensMode(const QString &m) {
    if (m_mode == m)
        return;
    m_mode = m;
    m_hoverTok = -1;
    emit modeChanged();
    update();
}

void StrandLensCanvas::setVisibleMask(const QVariantList &m) {
    m_visibleMask = m;
    emit dataChanged();
    update();
}

void StrandLensCanvas::setShowWhole(bool v) {
    if (m_showWhole == v)
        return;
    m_showWhole = v;
    emit dataChanged();
    update();
}

void StrandLensCanvas::setAutoOrbit(bool v) {
    if (m_autoOrbit == v)
        return;
    m_autoOrbit = v;
    emit modeChanged();
    update();
}

void StrandLensCanvas::setAccent(const QString &c) {
    if (m_accent == c)
        return;
    m_accent = c;
    emit dataChanged();
    update();
}

void StrandLensCanvas::resetView() {
    m_yaw = 0.58;
    m_pitch = 0.34;
    m_zoom = 1.0;
    update();
}

bool StrandLensCanvas::isStrandVisible(int k) const {
    if (k < 0 || k >= m_visibleMask.size())
        return true;
    return m_visibleMask[k].toBool();
}

void StrandLensCanvas::hoverMoveEvent(QHoverEvent *event) {
    m_hoverPos = event->position();
    if (m_mode == "surprisal_wave") {
        const QVariantList toks = m_trace.value("tokens").toList();
        const int S = toks.size();
        const double padL = 46.0, padR = 16.0;
        const double pw = std::max(1.0, width() - padL - padR);
        if (S > 1 && m_hoverPos.x() >= padL && m_hoverPos.x() <= width() - padR) {
            int idx = int(std::round(((m_hoverPos.x() - padL) / pw) * (S - 1)));
            m_hoverTok = std::clamp(idx, 0, S - 1);
            update();
        }
    } else if (m_mode == "surprisal_sphere") {
        update();
    }
}

void StrandLensCanvas::hoverLeaveEvent(QHoverEvent *) {
    m_hoverPos = QPointF(-1.0, -1.0);
    m_hoverTok = -1;
    update();
}

void StrandLensCanvas::mousePressEvent(QMouseEvent *event) {
    if (m_mode == "surprisal_sphere" && event->button() == Qt::LeftButton) {
        m_dragging = true;
        m_lastMouse = event->position();
        event->accept();
    }
}

void StrandLensCanvas::mouseMoveEvent(QMouseEvent *event) {
    if (m_dragging) {
        const QPointF d = event->position() - m_lastMouse;
        m_lastMouse = event->position();
        m_yaw += d.x() * 0.011;
        m_pitch = std::clamp(m_pitch + d.y() * 0.011, -1.35, 1.35);
        update();
        event->accept();
    }
}

void StrandLensCanvas::mouseReleaseEvent(QMouseEvent *) {
    m_dragging = false;
}

void StrandLensCanvas::mouseDoubleClickEvent(QMouseEvent *) {
    resetView();
}

void StrandLensCanvas::wheelEvent(QWheelEvent *event) {
    if (m_mode == "surprisal_sphere") {
        const double delta = event->angleDelta().y() / 120.0;
        m_zoom = std::clamp(m_zoom * std::pow(1.12, delta), 0.55, 2.6);
        update();
        event->accept();
    }
}

void StrandLensCanvas::paint(QPainter *p) {
    const int W = int(width());
    const int H = int(height());
    if (W <= 12 || H <= 12)
        return;

    p->fillRect(0, 0, W, H, QColor("#0b0e16"));

    if (m_trace.isEmpty() || m_trace.value("tokens").toList().isEmpty()) {
        QFont f("monospace");
        f.setPixelSize(11);
        p->setFont(f);
        p->setPen(QColor("#64748b"));
        p->drawText(QRect(16, 0, W - 32, H), Qt::AlignCenter | Qt::TextWordWrap,
                    "Click TRACE PROMPT or WEAVE + TRACE above to project all strands and the merged Whole onto the Surprisal Sphere.");
        return;
    }

    if (m_mode == "surprisal_sphere")
        paintSurprisalSphere(p);
    else if (m_mode == "surprisal_wave")
        paintSurprisalWave(p);
    else if (m_mode == "depth_ribbon")
        paintDepthRibbon(p);
    else if (m_mode == "cohesion_matrix")
        paintCohesionMatrix(p);
}

// ── 1. 3D SURPRISAL SPHERE (PER-STRAND PATHS + MERGED WHOLE SPINE) ──────────

void StrandLensCanvas::paintSurprisalSphere(QPainter *p) {
    const double W = width();
    const double H = height();
    const double cx = W * 0.50;
    const double cy = H * 0.52;
    const double baseRad = std::min(W, H) * 0.36 * m_zoom;

    // Subtle radial backdrop halo
    QRadialGradient halo(cx, cy, baseRad * 1.45);
    halo.setColorAt(0.0, QColor(28, 36, 58, 95));
    halo.setColorAt(0.65, QColor(14, 18, 29, 30));
    halo.setColorAt(1.0, QColor(11, 14, 22, 0));
    p->fillRect(0, 0, int(W), int(H), halo);

    // Draw translucent reference inner sphere (r=0.62: low surprisal) & outer shock shell (r=1.14)
    auto drawRing = [&](double r, double lat, bool meridian, double lon, const QColor &col) {
        QPainterPath path;
        bool started = false;
        const int N = 56;
        for (int i = 0; i <= N; ++i) {
            const double t = (double(i) / N) * 2.0 * kPi;
            Vec3 v;
            if (!meridian) {
                const double cl = std::cos(lat), sl = std::sin(lat);
                v = {r * cl * std::cos(t), r * sl, r * cl * std::sin(t)};
            } else {
                const double cl = std::cos(lon), sl = std::sin(lon);
                v = {r * std::cos(t) * cl, r * std::sin(t), r * std::cos(t) * sl};
            }
            const Vec3 rv = rot3(v, m_yaw, m_pitch);
            QPointF pt;
            double d = 0;
            if (proj3(cx, cy, baseRad, rv, pt, d)) {
                if (!started) { path.moveTo(pt); started = true; }
                else path.lineTo(pt);
            }
        }
        p->setPen(QPen(col, 1.0));
        p->setBrush(Qt::NoBrush);
        p->drawPath(path);
    };

    // Inner shell latitude/longitude grid
    for (double lat : {-0.55, 0.0, 0.55})
        drawRing(0.62, lat, false, 0.0, QColor(100, 116, 139, lat == 0.0 ? 55 : 28));
    for (int m = 0; m < 4; ++m)
        drawRing(0.62, 0.0, true, m * kPi * 0.25, QColor(100, 116, 139, 26));
    // Outer surprisal shock equator (r=1.14)
    drawRing(1.14, 0.0, false, 0.0, QColor(248, 113, 113, 32));

    const QVariantList toks = m_trace.value("tokens").toList();
    const QVariantList strands = m_trace.value("strands").toList();
    const QVariantMap whole = m_trace.value("whole").toMap();
    const int S = toks.size();
    const int K = strands.size();

    struct Seg3 {
        QPointF a, b;
        double depth;
        QColor col;
        double width;
        bool isWhole;
    };
    struct Node3 {
        QPointF pt;
        double depth;
        double surp;
        QColor col;
        int selfIdx; // -1 for WHOLE
        int tokIdx;
        bool isLast;
        QString label;
    };

    std::vector<Seg3> segs;
    std::vector<Node3> nodes;

    auto addTrajectory = [&](const QVariantList &coords, const QVariantList &surps,
                             const QColor &col, int selfIdx, double lineW, const QString &name) {
        const int n = std::min(int(coords.size()), S);
        QPointF prevPt;
        double prevD = 0.0;
        bool hasPrev = false;
        for (int t = 0; t < n; ++t) {
            const QVariantList c = coords[t].toList();
            if (c.size() < 3) continue;
            const Vec3 v{c[0].toDouble(), c[1].toDouble(), c[2].toDouble()};
            const Vec3 rv = rot3(v, m_yaw, m_pitch);
            QPointF pt;
            double d = 0.0;
            if (!proj3(cx, cy, baseRad, rv, pt, d)) {
                hasPrev = false;
                continue;
            }
            const double surp = (t < surps.size()) ? surps[t].toDouble() : 0.0;
            // Subtle radial surprisal spike tether from inner shell (r=0.62) for shocked tokens
            if (surp >= 4.2) {
                const double norm = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
                if (norm > 0.65) {
                    const double s0 = 0.62 / norm;
                    const Vec3 baseV = rot3({v.x * s0, v.y * s0, v.z * s0}, m_yaw, m_pitch);
                    QPointF basePt;
                    double bd = 0.0;
                    if (proj3(cx, cy, baseRad, baseV, basePt, bd)) {
                        QColor tether = col;
                        tether.setAlpha(68);
                        segs.push_back({basePt, pt, 0.5 * (bd + d), tether, 0.9, false});
                    }
                }
            }
            if (hasPrev) {
                const double frac = double(t) / std::max(1, n - 1);
                QColor sc = col;
                sc.setAlpha(int((selfIdx < 0 ? 110 : 75) + frac * (selfIdx < 0 ? 145 : 155)));
                segs.push_back({prevPt, pt, 0.5 * (prevD + d), sc, lineW * (0.75 + 0.55 * frac), selfIdx < 0});
            }
            nodes.push_back({pt, d, surp, col, selfIdx, t, t == n - 1, name});
            prevPt = pt;
            prevD = d;
            hasPrev = true;
        }
    };

    for (int k = 0; k < K; ++k) {
        if (!isStrandVisible(k))
            continue;
        const QVariantMap sm = strands[k].toMap();
        addTrajectory(sm.value("coords").toList(), sm.value("surprisal").toList(),
                      kSelfColors[k % 9], k, 1.9, sm.value("name").toString());
    }
    if (m_showWhole && !whole.isEmpty()) {
        addTrajectory(whole.value("coords").toList(), whole.value("surprisal").toList(),
                      QColor("#f8fafc"), -1, 2.8, "WHOLE");
    }

    // Painter's algorithm (back-to-front by camera depth)
    std::sort(segs.begin(), segs.end(), [](const Seg3 &a, const Seg3 &b) { return a.depth > b.depth; });
    for (const auto &s : segs) {
        QPen pen(s.col, s.width, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
        p->setPen(pen);
        p->drawLine(s.a, s.b);
    }

    // Draw nodes & find closest node to cursor for hover callout
    std::sort(nodes.begin(), nodes.end(), [](const Node3 &a, const Node3 &b) { return a.depth > b.depth; });
    const Node3 *hovered = nullptr;
    double bestDist = 18.0;

    QFont fTag("monospace");
    fTag.setPixelSize(9);
    fTag.setBold(true);
    p->setFont(fTag);

    for (const auto &nd : nodes) {
        const double r = nd.isLast ? (nd.selfIdx < 0 ? 5.5 : 4.5) : (nd.surp > 4.5 ? 2.8 : 1.7);
        QColor fill = nd.col;
        fill.setAlpha(nd.isLast ? 255 : (nd.surp > 4.5 ? 215 : 135));
        p->setPen(nd.isLast ? QPen(QColor("#0b0e16"), 1.2) : Qt::NoPen);
        p->setBrush(fill);
        p->drawEllipse(nd.pt, r, r);

        if (nd.isLast) {
            p->setPen(nd.col);
            p->drawText(nd.pt + QPointF(7, 3), nd.label);
        }
        if (m_hoverPos.x() >= 0) {
            const double dist = std::hypot(nd.pt.x() - m_hoverPos.x(), nd.pt.y() - m_hoverPos.y());
            if (dist < bestDist) {
                bestDist = dist;
                hovered = &nd;
            }
        }
    }

    // Corner HUD: legend & drag hint
    QFont fHud("monospace");
    fHud.setPixelSize(9);
    p->setFont(fHud);
    p->setPen(QColor("#94a3b8"));
    p->drawText(10, 16, QString("SURPRISAL SPHERE (3D SVD · r = surprisal nats)  ·  %1 tokens").arg(S));
    p->setPen(QColor("#64748b"));
    p->drawText(10, int(H) - 8, "Drag: orbit  ·  Wheel: zoom  ·  Double-click: reset  ·  Inner shell = calm · Outer spikes = shocked");

    // Hover inspector pill
    if (hovered != nullptr && hovered->tokIdx >= 0 && hovered->tokIdx < S) {
        const QString tokTxt = toks[hovered->tokIdx].toString().replace('\n', "↵");
        const QString line1 = QString("%1  ·  tok #%2  %3")
                                  .arg(hovered->label)
                                  .arg(hovered->tokIdx)
                                  .arg(tokTxt);
        const QString line2 = QString("surprisal = %1 nats").arg(hovered->surp, 0, 'f', 2);
        const QRect box(int(W) - 236, 10, 226, 40);
        p->setPen(QPen(hovered->col, 1));
        p->setBrush(QColor(15, 20, 32, 232));
        p->drawRoundedRect(box, 4, 4);
        p->setPen(QColor("#f8fafc"));
        p->drawText(box.adjusted(8, 4, -8, -18), Qt::AlignLeft | Qt::AlignVCenter, line1);
        p->setPen(hovered->col);
        p->drawText(box.adjusted(8, 20, -8, -4), Qt::AlignLeft | Qt::AlignVCenter, line2);
    }
}

// ── 2. PER-TOKEN MULTI-STRAND SURPRISAL WAVEFORM ────────────────────────────

void StrandLensCanvas::paintSurprisalWave(QPainter *p) {
    const double W = width(), H = height();
    const double padL = 46.0, padR = 16.0, padT = 28.0, padB = 34.0;
    const double pw = std::max(10.0, W - padL - padR);
    const double ph = std::max(10.0, H - padT - padB);

    const QVariantList toks = m_trace.value("tokens").toList();
    const QVariantList strands = m_trace.value("strands").toList();
    const QVariantMap whole = m_trace.value("whole").toMap();
    const int S = toks.size();
    const int K = strands.size();
    if (S < 2) return;

    // Find max surprisal for clean Y scaling
    double yMax = 6.0;
    auto scanMax = [&](const QVariantList &arr) {
        for (const QVariant &v : arr) yMax = std::max(yMax, v.toDouble());
    };
    scanMax(whole.value("surprisal").toList());
    for (int k = 0; k < K; ++k)
        if (isStrandVisible(k)) scanMax(strands[k].toMap().value("surprisal").toList());
    yMax = std::min(14.5, std::ceil(yMax));

    QFont f("monospace");
    f.setPixelSize(9);
    p->setFont(f);
    p->setPen(QColor("#94a3b8"));
    p->drawText(10, 16, "PER-TOKEN SURPRISAL WAVEFORM (nats)  ·  STRANDS vs WHOLE  +  L30 WINNING SELF");

    // Horizontal grid
    for (int g = 0; g <= 4; ++g) {
        const double val = (yMax * g) / 4.0;
        const double y = padT + ph * (1.0 - double(g) / 4.0);
        p->setPen(QPen(QColor(31, 38, 54), 1));
        p->drawLine(QPointF(padL, y), QPointF(W - padR, y));
        p->setPen(QColor("#64748b"));
        p->drawText(QRectF(4, y - 6, padL - 8, 12), Qt::AlignRight | Qt::AlignVCenter, QString::number(val, 'f', 1));
    }

    auto drawCurve = [&](const QVariantList &arr, const QColor &col, double lw) {
        QPainterPath path;
        const int n = std::min(int(arr.size()), S);
        for (int t = 0; t < n; ++t) {
            const double x = padL + (double(t) / (S - 1)) * pw;
            const double y = padT + ph * (1.0 - std::clamp(arr[t].toDouble() / yMax, 0.0, 1.0));
            if (t == 0) path.moveTo(x, y);
            else path.lineTo(x, y);
        }
        p->setPen(QPen(col, lw, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p->setBrush(Qt::NoBrush);
        p->drawPath(path);
    };

    for (int k = 0; k < K; ++k) {
        if (!isStrandVisible(k)) continue;
        QColor c = kSelfColors[k % 9];
        c.setAlpha(205);
        drawCurve(strands[k].toMap().value("surprisal").toList(), c, 1.5);
    }
    if (m_showWhole)
        drawCurve(whole.value("surprisal").toList(), QColor("#f8fafc"), 2.4);

    // Bottom L30 fronting winner bar
    const QVariantList leads = whole.value("merge_lead").toList();
    const double segW = pw / std::max(1, S);
    for (int t = 0; t < std::min(S, int(leads.size())); ++t) {
        const int ld = leads[t].toInt();
        p->fillRect(QRectF(padL + t * segW, H - padB + 6, std::max(1.5, segW - 0.5), 7), kSelfColors[ld % 9]);
    }
    p->setPen(QColor("#64748b"));
    p->drawText(4, int(H) - 10, "L30");

    // Hover crosshair & readout
    if (m_hoverTok >= 0 && m_hoverTok < S) {
        const double hx = padL + (double(m_hoverTok) / (S - 1)) * pw;
        p->setPen(QPen(QColor(226, 232, 240, 110), 1, Qt::DashLine));
        p->drawLine(QPointF(hx, padT), QPointF(hx, padT + ph));

        const QVariantList wSurp = whole.value("surprisal").toList();
        const double ws = (m_hoverTok < wSurp.size()) ? wSurp[m_hoverTok].toDouble() : 0.0;
        QStringList parts;
        parts << QString("WHOLE:%1").arg(ws, 0, 'f', 2);
        for (int k = 0; k < K; ++k) {
            if (!isStrandVisible(k)) continue;
            const QVariantList ss = strands[k].toMap().value("surprisal").toList();
            if (m_hoverTok < ss.size())
                parts << QString("S%1:%2").arg(k).arg(ss[m_hoverTok].toDouble(), 0, 'f', 2);
        }
        const QString tokS = toks[m_hoverTok].toString().replace('\n', "↵");
        p->setPen(QColor("#e5e7eb"));
        p->drawText(QRectF(padL, H - 17, pw, 15), Qt::AlignLeft | Qt::AlignVCenter,
                    QString("#%1 '%2'  |  %3").arg(m_hoverTok).arg(tokS).arg(parts.join("  ")));
    }
}

// ── 3. DEPTH DIVERGENCE RIBBON (L0 -> L39 + LINK LAYER MARKERS) ─────────────

void StrandLensCanvas::paintDepthRibbon(QPainter *p) {
    const double W = width(), H = height();
    const double padL = 46.0, padR = 16.0, padT = 28.0, padB = 26.0;
    const double pw = std::max(10.0, W - padL - padR);
    const double ph = std::max(10.0, H - padT - padB);

    const QVariantMap dp = m_trace.value("depth_profile").toMap();
    const QVariantList layers = dp.value("layers").toList();
    const QVariantList linkLayers = dp.value("link_layers").toList();
    const QVariantList divMat = dp.value("divergence").toList();
    const QVariantList strands = m_trace.value("strands").toList();
    const int bandStart = dp.value("band_start", 10).toInt();
    const int mergeLayer = dp.value("merge_layer", 30).toInt();
    if (layers.size() < 2) return;

    const double maxL = std::max(1.0, layers.last().toDouble());
    double maxDiv = 0.08;
    for (int k = 0; k < divMat.size(); ++k) {
        if (!isStrandVisible(k)) continue;
        for (const QVariant &v : divMat[k].toList())
            maxDiv = std::max(maxDiv, v.toDouble());
    }
    maxDiv *= 1.15;

    auto xOf = [&](double lyr) { return padL + (lyr / maxL) * pw; };

    // Shaded Private Band [L10, L30)
    p->fillRect(QRectF(xOf(bandStart), padT, xOf(mergeLayer) - xOf(bandStart), ph), QColor(167, 139, 250, 18));

    QFont f("monospace");
    f.setPixelSize(9);
    p->setFont(f);
    p->setPen(QColor("#94a3b8"));
    p->drawText(10, 16, "DEPTH BIFURCATION RIBBON (L0→L39)  ·  COSINE DISTANCE FROM ENSEMBLE CENTROID");

    // Link layer vertical markers
    for (const QVariant &lv : linkLayers) {
        const double lx = xOf(lv.toDouble());
        p->setPen(QPen(QColor(56, 189, 248, 55), 1, Qt::DotLine));
        p->drawLine(QPointF(lx, padT), QPointF(lx, padT + ph));
        p->setPen(QColor("#38bdf8"));
        p->drawText(QRectF(lx - 14, H - padB + 4, 28, 14), Qt::AlignCenter, "L" + QString::number(lv.toInt()));
    }
    // Merge layer marker
    const double mx = xOf(mergeLayer);
    p->setPen(QPen(QColor(251, 191, 36, 130), 1.4, Qt::DashLine));
    p->drawLine(QPointF(mx, padT), QPointF(mx, padT + ph));
    p->setPen(QColor("#fbbf24"));
    p->drawText(QRectF(mx - 18, padT + 2, 36, 12), Qt::AlignCenter, "M" + QString::number(mergeLayer));

    // Horizontal Y grid
    for (int g = 0; g <= 3; ++g) {
        const double val = (maxDiv * g) / 3.0;
        const double y = padT + ph * (1.0 - double(g) / 3.0);
        p->setPen(QPen(QColor(31, 38, 54), 1));
        p->drawLine(QPointF(padL, y), QPointF(W - padR, y));
        p->setPen(QColor("#64748b"));
        p->drawText(QRectF(4, y - 6, padL - 8, 12), Qt::AlignRight | Qt::AlignVCenter, QString::number(val, 'f', 2));
    }

    // Per-strand divergence curves
    for (int k = 0; k < divMat.size(); ++k) {
        if (!isStrandVisible(k)) continue;
        const QVariantList row = divMat[k].toList();
        QPainterPath path;
        const int n = std::min(row.size(), layers.size());
        for (int i = 0; i < n; ++i) {
            const double x = xOf(layers[i].toDouble());
            const double y = padT + ph * (1.0 - std::clamp(row[i].toDouble() / maxDiv, 0.0, 1.0));
            if (i == 0) path.moveTo(x, y);
            else path.lineTo(x, y);
        }
        const QColor col = kSelfColors[k % 9];
        p->setPen(QPen(col, 2.0, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p->setBrush(Qt::NoBrush);
        p->drawPath(path);

        // End label
        if (n > 0) {
            const double ex = xOf(layers[n - 1].toDouble());
            const double ey = padT + ph * (1.0 - std::clamp(row[n - 1].toDouble() / maxDiv, 0.0, 1.0));
            p->setBrush(col);
            p->setPen(Qt::NoPen);
            p->drawEllipse(QPointF(ex, ey), 3.0, 3.0);
            p->setPen(col);
            const QString nm = (k < strands.size()) ? strands[k].toMap().value("name").toString() : QString("S%1").arg(k);
            p->drawText(QPointF(ex - 26, ey - 5), nm);
        }
    }
}

// ── 4. COHESION MATRIX (COSINE SIMILARITY & JS DIVERGENCE: STRANDS + WHOLE) ─

void StrandLensCanvas::paintCohesionMatrix(QPainter *p) {
    const double W = width(), H = height();
    const QVariantMap coh = m_trace.value("cohesion").toMap();
    const QVariantList labels = coh.value("labels").toList();
    const QVariantList cosM = coh.value("cosine").toList();
    const QVariantList jsM = coh.value("js_div").toList();
    const int N = labels.size();
    if (N < 2) return;

    QFont f("monospace");
    f.setPixelSize(9);
    p->setFont(f);
    p->setPen(QColor("#94a3b8"));
    p->drawText(10, 16, "STRANDS ↔ WHOLE COHESION MATRIX  (LEFT: HIDDEN COSINE · RIGHT: NEXT-TOKEN JS DIVERGENCE)");

    auto drawMat = [&](const QVariantList &mat, double x0, double y0, double mw, double mh, bool isJs, const QString &title) {
        p->setPen(QColor("#cbd5e1"));
        p->drawText(QRectF(x0, y0, mw, 14), Qt::AlignCenter, title);
        const double gx = x0 + 44.0, gy = y0 + 28.0;
        const double gw = std::max(20.0, mw - 48.0), gh = std::max(20.0, mh - 34.0);
        const double cw = gw / N, ch = gh / N;

        for (int i = 0; i < N; ++i) {
            const QColor lc = (i == N - 1) ? QColor("#f8fafc") : kSelfColors[i % 9];
            const QString shortL = labels[i].toString().left(5);
            p->setPen(lc);
            p->drawText(QRectF(gx + i * cw, gy - 14, cw, 13), Qt::AlignCenter, shortL);
            p->drawText(QRectF(x0, gy + i * ch, 40, ch), Qt::AlignRight | Qt::AlignVCenter, shortL);

            const QVariantList row = (i < mat.size()) ? mat[i].toList() : QVariantList();
            for (int j = 0; j < N; ++j) {
                const double v = (j < row.size()) ? row[j].toDouble() : 0.0;
                const QRectF cell(gx + j * cw + 1, gy + i * ch + 1, std::max(4.0, cw - 2), std::max(4.0, ch - 2));
                QColor fill;
                if (i == j) {
                    fill = QColor("#181f2e");
                } else if (!isJs) {
                    const double t = std::clamp((v - 0.3) / 0.7, 0.0, 1.0);
                    fill = QColor(int(18 + 38 * t), int(24 + 165 * t), int(38 + 120 * t));
                } else {
                    const double t = std::clamp(v / 0.35, 0.0, 1.0);
                    fill = QColor(int(20 + 220 * t), int(24 + 85 * t), int(38 + 75 * t));
                }
                p->fillRect(cell, fill);
                if (i == N - 1 || j == N - 1) {
                    p->setPen(QPen(QColor(248, 250, 252, 85), 1));
                    p->drawRect(cell);
                }
                if (cw >= 24 && ch >= 14) {
                    p->setPen(i == j ? QColor("#475569") : QColor("#f8fafc"));
                    p->drawText(cell, Qt::AlignCenter, QString::number(v, 'f', 2));
                }
            }
        }
    };

    const double mid = W * 0.5;
    drawMat(cosM, 8, 22, mid - 14, H - 28, false, "HIDDEN COSINE SIMILARITY (↑ closer)");
    drawMat(jsM, mid + 6, 22, mid - 14, H - 28, true, "NEXT-TOKEN JS DIVERGENCE (↑ distinct)");
}
