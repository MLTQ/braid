import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

ApplicationWindow {
    id: win
    visible: true
    width: 1320
    height: 880
    minimumWidth: 900
    minimumHeight: 620
    title: "Braid — Kotodama Strands Workbench"
    color: "#0b0d12"

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.primary: "#111622"
    Material.background: "#0b0d12"
    Material.roundedScale: theme.radius

    property int activeTab: 0
    property bool showHelp: false
    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"
    readonly property var selfColors: ["#38bdf8", "#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#fb923c", "#2dd4bf", "#f87171", "#e879f9"]

    function selfColor(idx) {
        return selfColors[idx % selfColors.length]
    }

    // Keyboard shortcuts
    Shortcut { sequence: "1"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 0 }
    Shortcut { sequence: "2"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 1 }
    Shortcut { sequence: "3"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 2 }
    Shortcut { sequence: "4"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 3 }
    Shortcut { sequence: "5"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 4 }
    Shortcut { sequence: "6"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 5 }
    Shortcut { sequence: "7"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 6 }
    Shortcut { sequence: "8"; context: Qt.ApplicationShortcut; onActivated: win.activeTab = 7 }
    Shortcut { sequence: "L"; context: Qt.ApplicationShortcut; onActivated: backend.toggleCut() }
    Shortcut { sequence: "D"; context: Qt.ApplicationShortcut; onActivated: backend.toggleDeltas() }
    Shortcut { sequence: "R"; context: Qt.ApplicationShortcut; onActivated: backend.restartServer() }
    Shortcut { sequence: "?"; context: Qt.ApplicationShortcut; onActivated: win.showHelp = !win.showHelp }
    Shortcut { sequence: "Escape"; context: Qt.ApplicationShortcut; onActivated: win.showHelp = false }
    Shortcut { sequence: "Ctrl+Q"; context: Qt.ApplicationShortcut; onActivated: Qt.quit() }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // ── TOP BAR ──────────────────────────────────────────────────────────
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 46
            color: "#0e121b"
            Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: panelBorder }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 8

                // Brand + status dot
                Rectangle {
                    width: 8; height: 8; radius: 4
                    color: backend.healthy ? "#34d399" : (backend.running ? "#fbbf24" : "#64748b")
                }
                Text {
                    text: "BRAID"
                    font.family: "monospace"
                    font.pixelSize: 13
                    font.bold: true
                    color: textPrimary
                }

                // Live status badge
                Rectangle {
                    Layout.preferredHeight: 24
                    Layout.preferredWidth: statusLbl.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: backend.healthy ? Qt.rgba(0.20, 0.83, 0.60, 0.14) : "#161b26"
                    border.width: 1
                    border.color: backend.healthy ? "#34d399" : panelBorder
                    Text {
                        id: statusLbl
                        anchors.centerIn: parent
                        text: backend.statusText
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        color: backend.healthy ? "#34d399" : textMuted
                    }
                }

                // GPU telemetry pills
                Repeater {
                    model: backend.gpuInfo
                    delegate: Rectangle {
                        visible: win.width > 1060 || modelData.index === backend.gpuIndex
                        Layout.preferredHeight: 24
                        Layout.preferredWidth: gpuTxt.implicitWidth + 14
                        radius: Math.min(4, theme.radius)
                        color: modelData.index === backend.gpuIndex ? "#171e2e" : "#111622"
                        border.width: 1
                        border.color: modelData.index === backend.gpuIndex ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.45) : panelBorder
                        Text {
                            id: gpuTxt
                            anchors.centerIn: parent
                            font.family: "monospace"
                            font.pixelSize: 10
                            color: modelData.index === backend.gpuIndex ? textPrimary : textMuted
                            text: "G" + modelData.index + " " + modelData.usedGb.toFixed(1) + "/" + Math.round(modelData.totalGb) + "G  " + modelData.tempC + "°C"
                        }
                    }
                }

                Item { Layout.fillWidth: true }

                // Quick Voice Dial pill
                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: vPillTxt.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: backend.mixAuto ? "#141a27" : Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.22)
                    border.width: 1
                    border.color: backend.mixAuto ? panelBorder : theme.accent
                    Text {
                        id: vPillTxt
                        anchors.centerIn: parent
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: !backend.mixAuto
                        color: backend.mixAuto ? textMuted : theme.accent
                        text: backend.voiceSummary
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.setVoiceAuto(!backend.mixAuto)
                    }
                }

                // Quick LINKS LIVE / CUT pill
                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: cutTxt.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: backend.strandCut ? Qt.rgba(0.97, 0.44, 0.44, 0.18) : Qt.rgba(0.20, 0.83, 0.60, 0.12)
                    border.width: 1
                    border.color: backend.strandCut ? "#f87171" : "#34d399"
                    Text {
                        id: cutTxt
                        anchors.centerIn: parent
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        color: backend.strandCut ? "#f87171" : "#34d399"
                        text: backend.strandCut ? "LINKS CUT" : "LINKS LIVE"
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.toggleCut()
                    }
                }

                // Quick DELTAS ON / OFF pill
                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: dltTxt.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: backend.strandDeltaOff ? Qt.rgba(0.98, 0.75, 0.14, 0.18) : "#141a27"
                    border.width: 1
                    border.color: backend.strandDeltaOff ? "#fbbf24" : panelBorder
                    Text {
                        id: dltTxt
                        anchors.centerIn: parent
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: backend.strandDeltaOff
                        color: backend.strandDeltaOff ? "#fbbf24" : textMuted
                        text: backend.strandDeltaOff ? "DELTAS OFF" : "DELTAS ON"
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.toggleDeltas()
                    }
                }

                // Quick TOROIDAL LOOP badge (cycles 1× → 2× → 4× → 6× → 8× → 12×)
                Rectangle {
                    Layout.preferredHeight: 26
                    Layout.preferredWidth: lpTxt.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: backend.loopPasses > 1 ? Qt.rgba(0.65, 0.55, 0.98, 0.22) : "#141a27"
                    border.width: 1
                    border.color: backend.loopPasses > 1 ? "#a78bfa" : panelBorder
                    Text {
                        id: lpTxt
                        anchors.centerIn: parent
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: backend.loopPasses > 1
                        color: backend.loopPasses > 1 ? "#c4b5fd" : textMuted
                        text: {
                            if (backend.loopPasses <= 1) return "LOOP 1×"
                            var tag = (backend.loopMode === "strand" ? "TORI " : "TORUS ") + backend.loopPasses + "×"
                            if (backend.torusEulerScale) tag += " · Δt=1/" + (backend.loopPasses - 1)
                            return tag
                        }
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            var presets = [1, 2, 4, 6, 8, 12]
                            var idx = presets.indexOf(backend.loopPasses)
                            backend.setLoopPasses(presets[(idx + 1) % presets.length])
                        }
                    }
                }

                // Launch / Stop button
                Rectangle {
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: 74
                    radius: Math.min(4, theme.radius)
                    color: backend.running ? "#2b1920" : theme.accent
                    border.width: backend.running ? 1 : 0
                    border.color: "#f87171"
                    Text {
                        anchors.centerIn: parent
                        text: backend.running ? "STOP" : "LAUNCH"
                        font.family: "monospace"
                        font.pixelSize: 10
                        font.bold: true
                        color: backend.running ? "#f87171" : theme.accentForeground
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.running ? backend.stopServer() : backend.launchServer()
                    }
                }

                // Restart button
                Rectangle {
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: 28
                    radius: Math.min(4, theme.radius)
                    color: "#151b28"
                    border.width: 1
                    border.color: panelBorder
                    Text { anchors.centerIn: parent; text: "R"; font.family: "monospace"; font.pixelSize: 11; color: textPrimary }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.restartServer() }
                }

                // Help button
                Rectangle {
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: 28
                    radius: Math.min(4, theme.radius)
                    color: "#151b28"
                    border.width: 1
                    border.color: panelBorder
                    Text { anchors.centerIn: parent; text: "?"; font.family: "monospace"; font.pixelSize: 11; color: textMuted }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: win.showHelp = !win.showHelp }
                }
            }
        }

        // ── MAIN BODY: LEFT RAIL + RIGHT WORKBENCH ───────────────────────────
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // LEFT RAIL (Engine, Revision, Sampling Law, Voice Dial, Lesions)
            Rectangle {
                Layout.preferredWidth: 296
                Layout.fillHeight: true
                color: "#0e121b"
                Rectangle { anchors.top: parent.top; anchors.bottom: parent.bottom; anchors.right: parent.right; width: 1; color: panelBorder }

                ScrollView {
                    anchors.fill: parent
                    clip: true
                    contentWidth: availableWidth

                    ColumnLayout {
                        width: parent.width - 20
                        x: 10
                        y: 10
                        spacing: 12

                        // ── REVISION SELECTOR ──
                        Text { text: "STRANDS REVISION (HF)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                        GridLayout {
                            Layout.fillWidth: true
                            columns: 3
                            columnSpacing: 4
                            rowSpacing: 4
                            Repeater {
                                model: [
                                    { id: "main",    sub: "5 selves" },
                                    { id: "shared",  sub: "4 · mem+" },
                                    { id: "private", sub: "4 · priv" },
                                    { id: "trunk",   sub: "4 · base" },
                                    { id: "ctrl",    sub: "no links" }
                                ]
                                delegate: Rectangle {
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 34
                                    radius: Math.min(4, theme.radius)
                                    property bool active: backend.revision === modelData.id
                                    color: active ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.20) : "#131926"
                                    border.width: 1
                                    border.color: active ? theme.accent : panelBorder
                                    Column {
                                        anchors.centerIn: parent
                                        spacing: 1
                                        Text {
                                            anchors.horizontalCenter: parent.horizontalCenter
                                            text: modelData.id.toUpperCase()
                                            font.family: "monospace"; font.pixelSize: 10; font.bold: active
                                            color: active ? textPrimary : textMuted
                                        }
                                        Text {
                                            anchors.horizontalCenter: parent.horizontalCenter
                                            text: modelData.sub
                                            font.family: "monospace"; font.pixelSize: 8
                                            color: active ? theme.accent : "#5b6578"
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: backend.switchRevision(modelData.id)
                                    }
                                }
                            }
                        }

                        // Architecture readout
                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: archCol.implicitHeight + 12
                            radius: Math.min(4, theme.radius)
                            color: "#111622"
                            border.width: 1
                            border.color: panelBorder
                            ColumnLayout {
                                id: archCol
                                anchors.fill: parent
                                anchors.margins: 6
                                spacing: 2
                                Text {
                                    text: backend.revision.indexOf("local:") === 0 ? backend.revision : ("kotodama-strands-500m@" + backend.revision)
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary
                                }
                                Text {
                                    Layout.fillWidth: true
                                    text: backend.archSummary
                                    font.family: "monospace"; font.pixelSize: 9; color: textMuted
                                    wrapMode: Text.Wrap
                                }
                                Text {
                                    visible: backend.vramMb > 0
                                    text: "VRAM " + (backend.vramMb / 1024.0).toFixed(2) + " GiB" + (backend.strandKGrown > 0 ? "  · +" + backend.strandKGrown + " grown" : "")
                                    font.family: "monospace"; font.pixelSize: 9; color: "#34d399"
                                }
                            }
                        }

                        // ── LOCAL GROWN CHECKPOINTS ──
                        ColumnLayout {
                            visible: backend.localModels.length > 0
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "LOCAL GROWN MODELS"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#34d399" }
                            Repeater {
                                model: backend.localModels
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28
                                    radius: Math.min(4, theme.radius)
                                    property bool active: backend.revision === ("local:" + modelData.name)
                                    color: active ? Qt.rgba(0.20, 0.83, 0.60, 0.18) : "#131926"
                                    border.width: 1; border.color: active ? "#34d399" : panelBorder
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 8; anchors.rightMargin: 6
                                        Text {
                                            Layout.fillWidth: true
                                            text: modelData.name + " (" + modelData.strand_k + "S)"
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: active
                                            color: active ? "#34d399" : textPrimary
                                            elide: Text.ElideRight
                                        }
                                        Text {
                                            text: {
                                                if (modelData.torus_mode && modelData.torus_mode !== "none" && modelData.torus_passes > 1) {
                                                    return modelData.torus_passes + "× " + (modelData.torus_mode === "strand" ? "TORI" : "TORUS") + (modelData.torus_euler ? " Δt" : "")
                                                }
                                                return modelData.memory_policy === "private" ? "PRIV" : "SHR"
                                            }
                                            font.family: "monospace"; font.pixelSize: 8
                                            font.bold: !!(modelData.torus_euler)
                                            color: (modelData.torus_mode && modelData.torus_mode !== "none" && modelData.torus_passes > 1) ? "#c4b5fd" : textMuted
                                        }
                                    }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: backend.loadLocalModel(modelData.name)
                                    }
                                }
                            }
                        }

                        // ── VOICE DIAL (StrandMerge.mix) ──
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "VOICE DIAL (MERGE L30)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                            Item { Layout.fillWidth: true }
                            Rectangle {
                                width: 42; height: 18; radius: Math.min(3, theme.radius)
                                color: backend.mixAuto ? theme.accent : "#182032"
                                Text { anchors.centerIn: parent; text: "AUTO"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: backend.mixAuto ? theme.accentForeground : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.setVoiceAuto(true) }
                            }
                            Rectangle {
                                width: 42; height: 18; radius: Math.min(3, theme.radius)
                                color: "#182032"; border.width: 1; border.color: panelBorder
                                Text { anchors.centerIn: parent; text: "EVEN"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.setEvenMix() }
                            }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Repeater {
                                model: backend.strandK
                                delegate: RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    property int sIdx: index
                                    property bool isPresent: index < backend.presentMask.length ? backend.presentMask[index] : true
                                    property double rawW: index < backend.mixWeights.length ? backend.mixWeights[index] : 0.2

                                    // Present toggle chip
                                    Rectangle {
                                        Layout.preferredWidth: 58; Layout.preferredHeight: 20
                                        radius: Math.min(3, theme.radius)
                                        color: isPresent ? Qt.rgba(Qt.color(win.selfColor(sIdx)).r, Qt.color(win.selfColor(sIdx)).g, Qt.color(win.selfColor(sIdx)).b, 0.22) : "#141822"
                                        border.width: 1
                                        border.color: isPresent ? win.selfColor(sIdx) : "#2a3245"
                                        Text {
                                            anchors.fill: parent; anchors.leftMargin: 3; anchors.rightMargin: 3
                                            horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
                                            elide: Text.ElideRight
                                            text: backend.selfLabel(sIdx)
                                            font.family: "monospace"; font.pixelSize: 8; font.bold: true
                                            color: isPresent ? win.selfColor(sIdx) : "#4b5563"
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: backend.togglePresent(sIdx)
                                            onDoubleClicked: backend.setSoloSelf(sIdx)
                                        }
                                    }

                                    Slider {
                                        Layout.fillWidth: true
                                        implicitHeight: 22
                                        from: 0.0; to: 1.0; stepSize: 0.05
                                        enabled: isPresent
                                        opacity: backend.mixAuto ? 0.45 : (isPresent ? 1.0 : 0.25)
                                        value: rawW
                                        onMoved: backend.setMixWeight(sIdx, value)
                                    }

                                    // Solo button
                                    Rectangle {
                                        Layout.preferredWidth: 34; Layout.preferredHeight: 20
                                        radius: Math.min(3, theme.radius)
                                        color: "#141a27"; border.width: 1; border.color: panelBorder
                                        Text {
                                            anchors.centerIn: parent
                                            text: backend.mixAuto ? "SOLO" : (Math.round(rawW * 100) + "%")
                                            font.family: "monospace"; font.pixelSize: 8; color: textMuted
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: backend.setSoloSelf(sIdx)
                                        }
                                    }
                                }
                            }
                        }

                        // ── LESION SWITCHES ──
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "CAUSAL LESIONS"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: "RESET"
                                font.family: "monospace"; font.pixelSize: 9; color: theme.accent
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.resetStrands() }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius)
                                color: backend.strandCut ? Qt.rgba(0.97, 0.44, 0.44, 0.20) : "#131926"
                                border.width: 1; border.color: backend.strandCut ? "#f87171" : panelBorder
                                Text { anchors.centerIn: parent; text: backend.strandCut ? "● CUT LINKS" : "○ CUT LINKS"; font.family: "monospace"; font.pixelSize: 9; font.bold: backend.strandCut; color: backend.strandCut ? "#f87171" : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.toggleCut() }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 28
                                radius: Math.min(4, theme.radius)
                                color: backend.strandDeltaOff ? Qt.rgba(0.98, 0.75, 0.14, 0.20) : "#131926"
                                border.width: 1; border.color: backend.strandDeltaOff ? "#fbbf24" : panelBorder
                                Text { anchors.centerIn: parent; text: backend.strandDeltaOff ? "● DELTAS OFF" : "○ DELTAS OFF"; font.family: "monospace"; font.pixelSize: 9; font.bold: backend.strandDeltaOff; color: backend.strandDeltaOff ? "#fbbf24" : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.toggleDeltas() }
                            }
                        }

                        // ── EULER TOROIDAL VERTICAL LOOP (2D DEPTH) ──
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "EULER TOROIDAL LOOP"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#c4b5fd" }
                            Item { Layout.fillWidth: true }
                            Text {
                                text: backend.loopPasses > 1
                                      ? (backend.loopPasses + "× · " + (backend.torusEulerScale ? ("Δt=1/" + (backend.loopPasses - 1)) : "unscaled"))
                                      : "1× BASE"
                                font.family: "monospace"; font.pixelSize: 9
                                color: backend.torusEulerScale && backend.loopPasses > 1 ? "#34d399" : textMuted
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 3
                            Repeater {
                                model: [1, 2, 3, 4, 6, 8, 12]
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 24
                                    radius: Math.min(4, theme.radius)
                                    property bool act: backend.loopPasses === modelData
                                    color: act ? Qt.rgba(0.65, 0.55, 0.98, 0.26) : "#131926"
                                    border.width: 1; border.color: act ? "#a78bfa" : panelBorder
                                    Text { anchors.centerIn: parent; text: modelData + "×"; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? "#c4b5fd" : textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.setLoopPasses(modelData) }
                                }
                            }
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Repeater {
                                model: [
                                    { id: "strand", lbl: "MULTI-TORI (STRAND)" },
                                    { id: "torus",  lbl: "PINCHED (TORUS)" }
                                ]
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 24
                                    radius: Math.min(4, theme.radius)
                                    property bool act: backend.loopMode === modelData.id
                                    color: act ? Qt.rgba(0.22, 0.74, 0.97, 0.20) : "#131926"
                                    border.width: 1; border.color: act ? "#38bdf8" : panelBorder
                                    Text { anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 8; font.bold: act; color: act ? "#38bdf8" : textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.setLoopMode(modelData.id) }
                                }
                            }
                        }

                        // ── SAMPLING LAWS (Kotodama laws.py) ──
                        Text { text: "SAMPLING LAW"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                        GridLayout {
                            Layout.fillWidth: true
                            columns: 3
                            columnSpacing: 4
                            rowSpacing: 4
                            Repeater {
                                model: ["tsumugi", "tsumugi-dialogue", "base", "pure", "chat", "greedy"]
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 24
                                    radius: Math.min(3, theme.radius)
                                    property bool active: backend.lawName === modelData
                                    color: active ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.18) : "#131926"
                                    border.width: 1; border.color: active ? theme.accent : panelBorder
                                    Text {
                                        anchors.centerIn: parent
                                        text: modelData === "tsumugi-dialogue" ? "DLG" : modelData.toUpperCase()
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: active
                                        color: active ? textPrimary : textMuted
                                    }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.lawName = modelData }
                                }
                            }
                        }

                        // Temp / Rep / Tokens compact controls
                        GridLayout {
                            Layout.fillWidth: true
                            columns: 3
                            columnSpacing: 6
                            rowSpacing: 2
                            Text { text: "TEMP"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            Text { text: "REP PEN"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            Text { text: "MAX TOK"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }

                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26; radius: Math.min(4, theme.radius)
                                color: "#131926"; border.width: 1; border.color: panelBorder
                                TextInput {
                                    anchors.fill: parent; anchors.margins: 4
                                    text: backend.temperature.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                    onEditingFinished: { var v = parseFloat(text); if (!isNaN(v)) backend.temperature = Math.max(0, Math.min(2.0, v)) }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26; radius: Math.min(4, theme.radius)
                                color: "#131926"; border.width: 1; border.color: panelBorder
                                TextInput {
                                    anchors.fill: parent; anchors.margins: 4
                                    text: backend.repPenalty.toFixed(2)
                                    font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                    onEditingFinished: { var v = parseFloat(text); if (!isNaN(v)) backend.repPenalty = Math.max(1.0, Math.min(2.0, v)) }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26; radius: Math.min(4, theme.radius)
                                color: "#131926"; border.width: 1; border.color: panelBorder
                                TextInput {
                                    anchors.fill: parent; anchors.margins: 4
                                    text: String(backend.maxTokens)
                                    font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                    onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) backend.maxTokens = v }
                                }
                            }
                        }

                        // GPU & Port
                        GridLayout {
                            Layout.fillWidth: true
                            columns: 3
                            columnSpacing: 6
                            rowSpacing: 2
                            Text { text: "PORT"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            Text { text: "GPU"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            Text { text: "SEED"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }

                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26; radius: Math.min(4, theme.radius)
                                color: "#131926"; border.width: 1; border.color: panelBorder
                                TextInput {
                                    anchors.fill: parent; anchors.margins: 4
                                    text: String(backend.port)
                                    font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                    onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) backend.port = v }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26; radius: Math.min(4, theme.radius)
                                color: "#131926"; border.width: 1; border.color: panelBorder
                                TextInput {
                                    anchors.fill: parent; anchors.margins: 4
                                    text: String(backend.gpuIndex)
                                    font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                    onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) backend.gpuIndex = v }
                                }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 26; radius: Math.min(4, theme.radius)
                                color: "#131926"; border.width: 1; border.color: panelBorder
                                TextInput {
                                    anchors.fill: parent; anchors.margins: 4
                                    text: String(backend.seed)
                                    font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                    onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) backend.seed = v }
                                }
                            }
                        }

                        // Error banner if any
                        Rectangle {
                            visible: backend.errorText.length > 0
                            Layout.fillWidth: true
                            Layout.preferredHeight: errLbl.implicitHeight + 10
                            radius: Math.min(4, theme.radius)
                            color: Qt.rgba(0.97, 0.44, 0.44, 0.14)
                            border.width: 1; border.color: "#f87171"
                            Text {
                                id: errLbl
                                anchors.fill: parent; anchors.margins: 5
                                text: backend.errorText
                                font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5"
                                wrapMode: Text.Wrap
                            }
                        }

                        Item { Layout.preferredHeight: 8 }
                    }
                }
            }

            // RIGHT WORKBENCH (Tab Bar + Active Tab)
            ColumnLayout {
                Layout.fillWidth: true
                Layout.fillHeight: true
                spacing: 0

                // Tab bar
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 38
                    color: "#0e121b"
                    Rectangle { anchors.left: parent.left; anchors.right: parent.right; anchors.bottom: parent.bottom; height: 1; color: panelBorder }

                    RowLayout {
                        id: tabBarRow
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        anchors.rightMargin: 10
                        spacing: 6

                        Repeater {
                            model: [
                                { id: 0, label: "[1] WEAVE" },
                                { id: 1, label: "[2] SELVES" },
                                { id: 2, label: "[3] LINKS" },
                                { id: 3, label: "[4] LEVERS" + (backend.activeLeverCount > 0 ? ("(" + backend.activeLeverCount + ")") : "") },
                                { id: 4, label: "[5] LOGS" },
                                { id: 5, label: "[6] GROW" + (backend.growRunning ? "●" : "") },
                                { id: 6, label: "[7] LENS" },
                                { id: 7, label: "[8] AFFECT" + (backend.activeAffectCount > 0 ? ("(" + backend.activeAffectCount + ")") : "") },
                                { id: 8, label: "[9] CROWN" }
                            ]
                            delegate: Rectangle {
                                Layout.preferredHeight: 24
                                Layout.preferredWidth: tLbl.implicitWidth + 12
                                radius: Math.min(4, theme.radius)
                                color: win.activeTab === modelData.id ? Qt.rgba(Qt.color(theme.accent).r, Qt.color(theme.accent).g, Qt.color(theme.accent).b, 0.18) : "transparent"
                                border.width: win.activeTab === modelData.id ? 1 : 0
                                border.color: theme.accent
                                Text {
                                    id: tLbl
                                    anchors.centerIn: parent
                                    text: modelData.label
                                    font.family: "monospace"
                                    font.pixelSize: 10
                                    font.bold: win.activeTab === modelData.id
                                    color: win.activeTab === modelData.id ? textPrimary : textMuted
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: win.activeTab = modelData.id
                                }
                            }
                        }

                        Item { Layout.fillWidth: true }

                        Text {
                            visible: tabBarRow.width > 820
                            font.family: "monospace"
                            font.pixelSize: 10
                            color: textMuted
                            text: "API  http://" + backend.host + ":" + backend.port + "/v1"
                        }
                    }
                }

                // Tab Stack
                StackLayout {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    currentIndex: win.activeTab

                    WeaveTab { accent: theme.accent; selfColors: win.selfColors }
                    SelvesTab { accent: theme.accent; selfColors: win.selfColors }
                    LinksTab { accent: theme.accent; selfColors: win.selfColors }
                    LeversTab { accent: theme.accent; selfColors: win.selfColors }
                    LogsTab { accent: theme.accent }
                    GrowTab { accent: theme.accent; selfColors: win.selfColors }
                    LensTab { accent: theme.accent; selfColors: win.selfColors }
                    AffectTab { accent: theme.accent; selfColors: win.selfColors }
                    CrownTab { accent: theme.accent; selfColors: win.selfColors }
                }
            }
        }
    }

    // Keyboard shortcuts modal overlay
    Rectangle {
        visible: win.showHelp
        anchors.fill: parent
        color: Qt.rgba(0, 0, 0, 0.68)
        z: 100
        MouseArea { anchors.fill: parent; onClicked: win.showHelp = false }
        Rectangle {
            anchors.centerIn: parent
            width: 380; height: helpCol.implicitHeight + 28
            radius: Math.min(6, theme.radius)
            color: "#111622"
            border.width: 1; border.color: theme.accent
            ColumnLayout {
                id: helpCol
                anchors.fill: parent; anchors.margins: 14
                spacing: 8
                Text { text: "BRAID KEYBOARD SHORTCUTS"; font.family: "monospace"; font.pixelSize: 12; font.bold: true; color: textPrimary }
                Repeater {
                    model: [
                        ["1 – 8", "Switch tabs (Weave, Selves, Links, Levers, Logs, Grow, Lens, Affect)"],
                        ["L", "Toggle LINKS LIVE / LINKS CUT"],
                        ["D", "Toggle Private Deltas ON / OFF"],
                        ["R", "Restart braid-serve"],
                        ["?", "Toggle this shortcuts overlay"],
                        ["Ctrl+Q", "Quit Braid"]
                    ]
                    delegate: RowLayout {
                        Layout.fillWidth: true
                        Text { Layout.preferredWidth: 72; text: modelData[0]; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: theme.accent }
                        Text { Layout.fillWidth: true; text: modelData[1]; font.family: "monospace"; font.pixelSize: 10; color: textMuted; wrapMode: Text.Wrap }
                    }
                }
            }
        }
    }
}
