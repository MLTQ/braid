import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string accent: "#a78bfa"
    property var selfColors: ["#38bdf8", "#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#fb923c", "#2dd4bf", "#f87171", "#e879f9"]

    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── EGV BANK BUILDER CARD ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: bankCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: bankCol
                    anchors.fill: parent; anchors.margins: 11
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "KOTODAMA ENTROPY-GRADIENT STEERING VECTORS (EGV)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        Text {
                            text: backend.egvLoaded ? "BANK READY" : "NO BANK"
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: backend.egvLoaded ? "#34d399" : "#fbbf24"
                        }
                    }

                    Text {
                        Layout.fillWidth: true
                        text: "Computes exact downstream gradients ∂F/∂h at the AttnRes write site, projects onto Cov(h) eigenband [16, 256), and Gram-Schmidt orthogonalizes Vrep, Vmargin, and Veos ⊥ V7 (entropy) so loops can be suppressed with entropy held flat."
                        font.family: "monospace"; font.pixelSize: 9; color: textMuted
                        wrapMode: Text.Wrap
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Text { text: "SITE LAYER:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Repeater {
                            model: [10, 14, 18, 24, 30]
                            delegate: Rectangle {
                                width: 38; height: 24; radius: Math.min(3, theme.radius)
                                property bool act: backend.egvSite === modelData
                                color: act ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.22) : "#141a27"
                                border.width: 1; border.color: act ? root.accent : panelBorder
                                Text { anchors.centerIn: parent; text: "L" + modelData; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? textPrimary : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.egvSite = modelData }
                            }
                        }

                        Item { Layout.fillWidth: true }

                        Rectangle {
                            Layout.preferredWidth: 156; Layout.preferredHeight: 28
                            radius: Math.min(4, theme.radius)
                            color: (!backend.healthy || backend.egvBuilding) ? "#1b2233" : root.accent
                            Text {
                                anchors.centerIn: parent
                                text: backend.egvBuilding ? "COMPUTING EGVs…" : "BUILD EGV BANK"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: (!backend.healthy || backend.egvBuilding) ? textMuted : theme.accentForeground
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.egvBuilding
                                onClicked: backend.buildEgv(backend.egvSite, 10, 36)
                            }
                        }
                    }

                    Text {
                        text: backend.egvMetaText
                        font.family: "monospace"; font.pixelSize: 9; color: backend.egvLoaded ? "#34d399" : textMuted
                    }
                }
            }

            // ── BLOCK-PERSISTENT STEERING LEVERS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: levCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: levCol
                    anchors.fill: parent; anchors.margins: 11
                    spacing: 10

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "BLOCK-PERSISTENT LEVERS (ATTNRES WRITE RULES)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }

                        // Rule K / N / S
                        Text { text: "RULE:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Repeater {
                            model: [
                                { id: "K", tip: "K (re-assert const)" },
                                { id: "N", tip: "N (norm-scaled)" },
                                { id: "S", tip: "S (single site)" }
                            ]
                            delegate: Rectangle {
                                width: 26; height: 22; radius: 3
                                property bool act: backend.leverRule === modelData.id
                                color: act ? root.accent : "#141a27"
                                border.width: 1; border.color: act ? root.accent : panelBorder
                                Text { anchors.centerIn: parent; text: modelData.id; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? theme.accentForeground : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.leverRule = modelData.id }
                            }
                        }

                        // Span decode / uniform
                        Text { text: "SPAN:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Repeater {
                            model: ["decode", "uniform"]
                            delegate: Rectangle {
                                width: 58; height: 22; radius: 3
                                property bool act: backend.leverSpan === modelData
                                color: act ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.22) : "#141a27"
                                border.width: 1; border.color: act ? root.accent : panelBorder
                                Text { anchors.centerIn: parent; text: modelData.toUpperCase(); font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? textPrimary : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.leverSpan = modelData }
                            }
                        }

                        Rectangle {
                            width: 64; height: 22; radius: 3
                            color: "#221820"; border.width: 1; border.color: "#7f1d1d"
                            Text { anchors.centerIn: parent; text: "ZERO ALL"; font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.resetLevers() }
                        }
                    }

                    // 4 EGV Dials
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        opacity: backend.egvLoaded ? 1.0 : 0.45

                        // V7 Entropy
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            Column {
                                Layout.preferredWidth: 210
                                Text { text: "V7  ·  ENTROPY DIAL"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#38bdf8" }
                                Text { text: "+ exploratory / − crisp & predictable"; font.family: "monospace"; font.pixelSize: 8; color: textMuted }
                            }
                            Slider {
                                Layout.fillWidth: true
                                enabled: backend.egvLoaded
                                from: -0.15; to: 0.15; stepSize: 0.01
                                value: backend.doseV7
                                onMoved: backend.doseV7 = value
                            }
                            Text { Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight; font.family: "monospace"; font.pixelSize: 10; color: textPrimary; text: (backend.doseV7 >= 0 ? "+" : "") + backend.doseV7.toFixed(2) }
                        }

                        // Vrepperp Anti-Loop
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            Column {
                                Layout.preferredWidth: 210
                                Text { text: "Vrep⊥V7  ·  ANTI-LOOP"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#f472b6" }
                                Text { text: "− suppresses loops (entropy held flat)"; font.family: "monospace"; font.pixelSize: 8; color: textMuted }
                            }
                            Slider {
                                Layout.fillWidth: true
                                enabled: backend.egvLoaded
                                from: -0.15; to: 0.15; stepSize: 0.01
                                value: backend.doseVrep
                                onMoved: backend.doseVrep = value
                            }
                            Text { Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight; font.family: "monospace"; font.pixelSize: 10; color: textPrimary; text: (backend.doseVrep >= 0 ? "+" : "") + backend.doseVrep.toFixed(2) }
                        }

                        // Vmargin Decisiveness
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            Column {
                                Layout.preferredWidth: 210
                                Text { text: "Vmargin⊥  ·  TOP-1 MARGIN"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#fbbf24" }
                                Text { text: "+ sharpens top-1 vs top-2 separation"; font.family: "monospace"; font.pixelSize: 8; color: textMuted }
                            }
                            Slider {
                                Layout.fillWidth: true
                                enabled: backend.egvLoaded
                                from: -0.15; to: 0.15; stepSize: 0.01
                                value: backend.doseVmargin
                                onMoved: backend.doseVmargin = value
                            }
                            Text { Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight; font.family: "monospace"; font.pixelSize: 10; color: textPrimary; text: (backend.doseVmargin >= 0 ? "+" : "") + backend.doseVmargin.toFixed(2) }
                        }

                        // Veos Stop Pressure
                        RowLayout {
                            Layout.fillWidth: true; spacing: 10
                            Column {
                                Layout.preferredWidth: 210
                                Text { text: "Veos⊥  ·  STOP PRESSURE"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#34d399" }
                                Text { text: "+ urges earlier EOS / − extends turns"; font.family: "monospace"; font.pixelSize: 8; color: textMuted }
                            }
                            Slider {
                                Layout.fillWidth: true
                                enabled: backend.egvLoaded
                                from: -0.15; to: 0.15; stepSize: 0.01
                                value: backend.doseVeos
                                onMoved: backend.doseVeos = value
                            }
                            Text { Layout.preferredWidth: 52; horizontalAlignment: Text.AlignRight; font.family: "monospace"; font.pixelSize: 10; color: textPrimary; text: (backend.doseVeos >= 0 ? "+" : "") + backend.doseVeos.toFixed(2) }
                        }
                    }
                }
            }

            // ── LIVE GEOMETRIC HEALTH & ATTNRES CARD ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: geoCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: geoCol
                    anchors.fill: parent; anchors.margins: 11
                    spacing: 8

                    Text { text: "GEOMETRIC HEALTH TELEMETRY (RANKME · ANISOTROPY · THROUGHPUT)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 3
                        columnSpacing: 10
                        rowSpacing: 6

                        Repeater {
                            model: [
                                { lbl: "RANKME (EFF. RANK)", val: backend.telemetry.rankme !== undefined ? Number(backend.telemetry.rankme).toFixed(2) : "—", col: "#38bdf8" },
                                { lbl: "ANISOTROPY (COS)",   val: backend.telemetry.anisotropy !== undefined ? Number(backend.telemetry.anisotropy).toFixed(4) : "—", col: "#a78bfa" },
                                { lbl: "RESIDUAL RMS NORM",  val: backend.telemetry.rms_norm !== undefined ? Number(backend.telemetry.rms_norm).toFixed(3) : "—", col: "#34d399" }
                            ]
                            delegate: Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 54
                                radius: Math.min(4, theme.radius)
                                color: "#0d1017"; border.width: 1; border.color: panelBorder
                                Column {
                                    anchors.centerIn: parent; spacing: 3
                                    Text { anchors.horizontalCenter: parent.horizontalCenter; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                    Text { anchors.horizontalCenter: parent.horizontalCenter; text: modelData.val; font.family: "monospace"; font.pixelSize: 16; font.bold: true; color: modelData.col }
                                }
                            }
                        }
                    }
                }
            }

            Item { Layout.preferredHeight: 10 }
        }
    }
}
