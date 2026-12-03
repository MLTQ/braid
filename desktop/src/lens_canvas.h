#pragma once

#include <QColor>
#include <QPointF>
#include <QQuickPaintedItem>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>

// Interactive C++ multi-strand optical lens widget.
// Modes: "surprisal_sphere" | "surprisal_wave" | "depth_ribbon" | "cohesion_matrix"
class StrandLensCanvas : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(QVariantMap traceData READ traceData WRITE setTraceData NOTIFY dataChanged)
    Q_PROPERTY(QString lensMode READ lensMode WRITE setLensMode NOTIFY modeChanged)
    Q_PROPERTY(QVariantList visibleMask READ visibleMask WRITE setVisibleMask NOTIFY dataChanged)
    Q_PROPERTY(bool showWhole READ showWhole WRITE setShowWhole NOTIFY dataChanged)
    Q_PROPERTY(bool autoOrbit READ autoOrbit WRITE setAutoOrbit NOTIFY modeChanged)
    Q_PROPERTY(QString accent READ accent WRITE setAccent NOTIFY dataChanged)

public:
    explicit StrandLensCanvas(QQuickItem *parent = nullptr);

    QVariantMap traceData() const { return m_trace; }
    void setTraceData(const QVariantMap &v);

    QString lensMode() const { return m_mode; }
    void setLensMode(const QString &m);

    QVariantList visibleMask() const { return m_visibleMask; }
    void setVisibleMask(const QVariantList &m);

    bool showWhole() const { return m_showWhole; }
    void setShowWhole(bool v);

    bool autoOrbit() const { return m_autoOrbit; }
    void setAutoOrbit(bool v);

    QString accent() const { return m_accent; }
    void setAccent(const QString &c);

    Q_INVOKABLE void resetView();

    void paint(QPainter *painter) override;

signals:
    void dataChanged();
    void modeChanged();

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private:
    bool isStrandVisible(int k) const;
    void paintSurprisalSphere(QPainter *p);
    void paintSurprisalWave(QPainter *p);
    void paintDepthRibbon(QPainter *p);
    void paintCohesionMatrix(QPainter *p);

    QVariantMap m_trace;
    QString m_mode = "surprisal_sphere";
    QVariantList m_visibleMask;
    bool m_showWhole = true;
    bool m_autoOrbit = true;
    QString m_accent = "#a78bfa";

    QTimer m_timer;
    double m_yaw = 0.58;
    double m_pitch = 0.34;
    double m_zoom = 1.0;
    bool m_dragging = false;
    QPointF m_lastMouse;
    QPointF m_hoverPos{-1.0, -1.0};
    int m_hoverTok = -1;
};
