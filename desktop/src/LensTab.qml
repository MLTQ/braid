import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Braid 1.0

Item {
    id: root
    property string accent: "#a78bfa"
    property var selfColors: ["#38bdf8", "#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#fb923c", "#2dd4bf", "#f87171", "#e879f9"]

    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"

    property string viewLayout: "grid"   // "grid" | "surprisal_sphere" | "surprisal_wave" | "depth_ribbon" | "cohesion_matrix"
    property bool showWhole: true
    property bool autoOrbit: true
    property var visMask: [true, true, true, true, true, true, true, true]

    function sCol(k) { return selfColors[k % selfColors.length] }

    function toggleVis(k) {
        var copy = visMask.slice()
        while (copy.length <= k) copy.push(true)
        copy[k] = !copy[k]
        visMask = copy
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // ── TOP CONTROL BAR ──
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: ctrlCol.implicitHeight + 16
            radius: Math.min(4, theme.radius)
            color: panelBg; border.width: 1; border.color: panelBorder

            ColumnLayout {
                id: ctrlCol
                anchors.fill: parent; anchors.margins: 8
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    // Prompt input
                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 32; radius: Math.min(4, theme.radius)
                        color: "#0b0d12"; border.width: 1; border.color: lensInput.activeFocus ? root.accent : panelBorder
                        TextInput {
                            id: lensInput
                            anchors.fill: parent; anchors.margins: 7
                            clip: true
                            text: "The lighthouse keeper opened the heavy iron door and stepped out into the salt wind, listening for a voice he remembered from another summer."
                            font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                            verticalAlignment: Text.AlignVCenter; selectByMouse: true
                            Keys.onReturnPressed: backend.runLensTrace(lensInput.text, 0)
                        }
                    }

                    Rectangle {
                        Layout.preferredWidth: 104; Layout.preferredHeight: 32; radius: Math.min(4, theme.radius)
                        color: (!backend.healthy || backend.lensRunning) ? "#1b2233" : root.accent
                        Text {
                            anchors.centerIn: parent
                            text: backend.lensRunning ? "TRACING…" : "TRACE PROMPT"
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: (!backend.healthy || backend.lensRunning) ? textMuted : theme.accentForeground
                        }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            enabled: backend.healthy && !backend.lensRunning
                            onClicked: backend.runLensTrace(lensInput.text, 0)
                        }
                    }

                    Rectangle {
                        Layout.preferredWidth: 122; Layout.preferredHeight: 32; radius: Math.min(4, theme.radius)
                        color: "#151c2c"; border.width: 1; border.color: panelBorder
                        Text {
                            anchors.centerIn: parent
                            text: "WEAVE + TRACE (+20)"
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: backend.healthy ? textPrimary : textMuted
                        }
                        MouseArea {
                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                            enabled: backend.healthy && !backend.lensRunning
                            onClicked: backend.runLensTrace(lensInput.text, 20)
                        }
                    }
                }

                // View selector + Visibility toggles + Presets
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 5

                    Repeater {
                        model: [
                            { id: "grid",             lbl: "2×2 ALL" },
                            { id: "surprisal_sphere", lbl: "SPHERE" },
                            { id: "surprisal_wave",   lbl: "SURPRISAL" },
                            { id: "depth_ribbon",     lbl: "DEPTH L0→39" },
                            { id: "cohesion_matrix",  lbl: "COHESION" }
                        ]
                        delegate: Rectangle {
                            height: 22; width: vl.implicitWidth + 12; radius: Math.min(3, theme.radius)
                            property bool act: root.viewLayout === modelData.id
                            color: act ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.22) : "#141a27"
                            border.width: 1; border.color: act ? root.accent : panelBorder
                            Text { id: vl; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? textPrimary : textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.viewLayout = modelData.id }
                        }
                    }

                    Rectangle { width: 1; height: 16; color: panelBorder }

                    // WHOLE toggle
                    Rectangle {
                        height: 22; width: 52; radius: 3
                        color: root.showWhole ? Qt.rgba(0.97, 0.98, 0.99, 0.18) : "#141a27"
                        border.width: 1; border.color: root.showWhole ? "#f8fafc" : panelBorder
                        Text { anchors.centerIn: parent; text: "WHOLE"; font.family: "monospace"; font.pixelSize: 9; font.bold: root.showWhole; color: root.showWhole ? "#f8fafc" : textMuted }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.showWhole = !root.showWhole }
                    }

                    // Per-strand color visibility toggles
                    Repeater {
                        model: backend.strandK
                        delegate: Rectangle {
                            property bool on: index < root.visMask.length ? root.visMask[index] : true
                            property color c: root.sCol(index)
                            height: 22; width: stL.implicitWidth + 10; radius: 3
                            color: on ? Qt.rgba(c.r, c.g, c.b, 0.22) : "#141a27"
                            border.width: 1; border.color: on ? c : panelBorder
                            Text { id: stL; anchors.centerIn: parent; text: backend.selfLabel(index); font.family: "monospace"; font.pixelSize: 8; font.bold: on; color: on ? c : "#4b5563" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.toggleVis(index) }
                        }
                    }

                    Item { Layout.fillWidth: true }

                    // Auto-orbit toggle
                    Rectangle {
                        height: 22; width: 50; radius: 3
                        color: root.autoOrbit ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.18) : "#141a27"
                        border.width: 1; border.color: root.autoOrbit ? root.accent : panelBorder
                        Text { anchors.centerIn: parent; text: "ORBIT"; font.family: "monospace"; font.pixelSize: 9; color: root.autoOrbit ? root.accent : textMuted }
                        MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.autoOrbit = !root.autoOrbit }
                    }

                    Text {
                        visible: backend.lensElapsedMs > 0
                        text: backend.lensElapsedMs.toFixed(0) + " ms"
                        font.family: "monospace"; font.pixelSize: 9; color: "#34d399"
                    }
                }
            }
        }

        // ── LENS VIEWPORT (2x2 GRID OR SINGLE MAXIMIZED LENS) ──
        GridLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            columns: root.viewLayout === "grid" ? 2 : 1
            columnSpacing: 8
            rowSpacing: 8

            // 1. 3D SURPRISAL SPHERE
            Rectangle {
                visible: root.viewLayout === "grid" || root.viewLayout === "surprisal_sphere"
                Layout.fillWidth: true; Layout.fillHeight: true
                radius: Math.min(4, theme.radius); color: "#0b0e16"
                border.width: 1; border.color: panelBorder
                clip: true
                StrandLensCanvas {
                    anchors.fill: parent
                    lensMode: "surprisal_sphere"
                    traceData: backend.lensTrace
                    visibleMask: root.visMask
                    showWhole: root.showWhole
                    autoOrbit: root.autoOrbit
                    accent: root.accent
                }
            }

            // 2. PER-TOKEN SURPRISAL WAVEFORM
            Rectangle {
                visible: root.viewLayout === "grid" || root.viewLayout === "surprisal_wave"
                Layout.fillWidth: true; Layout.fillHeight: true
                radius: Math.min(4, theme.radius); color: "#0b0e16"
                border.width: 1; border.color: panelBorder
                clip: true
                StrandLensCanvas {
                    anchors.fill: parent
                    lensMode: "surprisal_wave"
                    traceData: backend.lensTrace
                    visibleMask: root.visMask
                    showWhole: root.showWhole
                    accent: root.accent
                }
            }

            // 3. DEPTH BIFURCATION RIBBON (L0 -> L39)
            Rectangle {
                visible: root.viewLayout === "grid" || root.viewLayout === "depth_ribbon"
                Layout.fillWidth: true; Layout.fillHeight: true
                radius: Math.min(4, theme.radius); color: "#0b0e16"
                border.width: 1; border.color: panelBorder
                clip: true
                StrandLensCanvas {
                    anchors.fill: parent
                    lensMode: "depth_ribbon"
                    traceData: backend.lensTrace
                    visibleMask: root.visMask
                    showWhole: root.showWhole
                    accent: root.accent
                }
            }

            // 4. COHESION MATRIX (STRANDS <-> WHOLE)
            Rectangle {
                visible: root.viewLayout === "grid" || root.viewLayout === "cohesion_matrix"
                Layout.fillWidth: true; Layout.fillHeight: true
                radius: Math.min(4, theme.radius); color: "#0b0e16"
                border.width: 1; border.color: panelBorder
                clip: true
                StrandLensCanvas {
                    anchors.fill: parent
                    lensMode: "cohesion_matrix"
                    traceData: backend.lensTrace
                    visibleMask: root.visMask
                    showWhole: root.showWhole
                    accent: root.accent
                }
            }
        }
    }
}
