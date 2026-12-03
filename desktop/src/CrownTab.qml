import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string accent: "#a78bfa"
    property var selfColors: ["#38bdf8", "#f472b6", "#fbbf24", "#34d399"]

    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"

    property string serverUrl: "http://127.0.0.1:8003"
    property bool connected: false
    property bool loaded: false
    property bool crownEnabled: true
    property int crownPasses: 6
    property string crownMode: "post-l23"
    property double expertOverlap: 1.0
    property var expertTopIds: [[], [], [], []]
    property bool cutLinks: false
    property bool mixAuto: true
    property var aliases: ["Analyst", "Builder", "Critic", "Synthesizer"]
    property var mixWeights: [0.25, 0.25, 0.25, 0.25]
    property var lastMergeW: [0.25, 0.25, 0.25, 0.25]
    property var hearMatrix: [
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1]
    ]
    property var lastLinkMass: [
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1],
        [0, 0, 0, 0, 1]
    ]
    property string statusMsg: "Click CONNECT to link with Squidling ingine-serve (--crown-tori)"
    property string probePrompt: "Explain why Euler step normalization dt = 1/N stabilizes weight-tied vertical looping in a multi-strand transformer, and note one CUDA implementation pitfall."
    property string probeOutput: ""
    property bool probeRunning: false
    property double probeMs: 0

    function refreshCrown() {
        var xhr = new XMLHttpRequest()
        xhr.open("GET", root.serverUrl + "/v1/crown")
        xhr.onreadystatechange = function() {
            if (xhr.readyState !== XMLHttpRequest.DONE) return
            if (xhr.status === 200) {
                try {
                    var j = JSON.parse(xhr.responseText)
                    root.connected = true
                    root.loaded = !!j.loaded
                    root.crownEnabled = !!j.enabled
                    root.crownPasses = j.passes || 6
                    root.crownMode = j.mode || "post-l23"
                    root.expertOverlap = (j.expert_overlap !== undefined) ? j.expert_overlap : 1.0
                    if (j.expert_top_ids && j.expert_top_ids.length === 4) root.expertTopIds = j.expert_top_ids
                    if (j.aliases && j.aliases.length === 4) root.aliases = j.aliases
                    if (j.last_merge_w && j.last_merge_w.length === 4) root.lastMergeW = j.last_merge_w
                    if (j.last_link_mass && j.last_link_mass.length === 4) root.lastLinkMass = j.last_link_mass
                    if (j.control) {
                        root.cutLinks = !!j.control.cut_links
                        root.mixAuto = !!j.control.mix_auto
                        if (j.control.mix && j.control.mix.length === 4) root.mixWeights = j.control.mix
                        if (j.control.hear && j.control.hear.length === 4) root.hearMatrix = j.control.hear
                    }
                    root.statusMsg = root.loaded
                        ? (root.crownMode === "deep-l18"
                            ? ("LIVE · DEEP L18..L22 · " + root.crownPasses + "× Euler · " + ((1.0 - root.expertOverlap) * 100).toFixed(0) + "% Disjoint MoE")
                            : ("LIVE · Post-L23 Crown-Tori · " + root.crownPasses + "× Euler (Δt=1/" + root.crownPasses + ")"))
                        : "Connected to ingine-serve, but no --crown-tori overlay loaded."
                } catch (e) {
                    root.statusMsg = "Parse error: " + e
                }
            } else {
                root.connected = false
                root.loaded = false
                root.statusMsg = "Offline (" + xhr.status + ") — launch: ingine-serve --crown-tori es_runs/crown_tori_4s.safetensors ..."
            }
        }
        xhr.send()
    }

    function pushCrown(patch) {
        var xhr = new XMLHttpRequest()
        xhr.open("POST", root.serverUrl + "/v1/crown")
        xhr.setRequestHeader("Content-Type", "application/json")
        xhr.onreadystatechange = function() {
            if (xhr.readyState !== XMLHttpRequest.DONE) return
            if (xhr.status === 200) {
                root.refreshCrown()
            } else {
                root.statusMsg = "POST /v1/crown error " + xhr.status + ": " + xhr.responseText
            }
        }
        xhr.send(JSON.stringify(patch))
    }

    function sendProbe() {
        if (root.probeRunning || root.probePrompt.trim().length === 0) return
        root.probeRunning = true
        root.probeOutput = "Generating via Inkling-2-Mini + Crown-Tori…"
        var t0 = Date.now()
        var xhr = new XMLHttpRequest()
        xhr.open("POST", root.serverUrl + "/v1/chat/completions")
        xhr.setRequestHeader("Content-Type", "application/json")
        xhr.onreadystatechange = function() {
            if (xhr.readyState !== XMLHttpRequest.DONE) return
            root.probeRunning = false
            root.probeMs = Date.now() - t0
            if (xhr.status === 200) {
                try {
                    var j = JSON.parse(xhr.responseText)
                    var msg = j.choices && j.choices.length > 0 ? j.choices[0].message : null
                    var content = msg ? (msg.content || "") : ""
                    var reasoning = msg ? (msg.reasoning_content || "") : ""
                    root.probeOutput = (reasoning.length > 0 ? ("[THINKING]\n" + reasoning + "\n\n[RESPONSE]\n") : "") + content
                    root.refreshCrown()
                } catch (e) {
                    root.probeOutput = "JSON parse error: " + e + "\n" + xhr.responseText
                }
            } else {
                root.probeOutput = "HTTP " + xhr.status + ": " + xhr.responseText
            }
        }
        xhr.send(JSON.stringify({
            model: "inkling-2-mini-abliterated",
            stream: false,
            max_tokens: 220,
            temperature: 0.6,
            messages: [{ role: "user", content: root.probePrompt }]
        }))
    }

    Component.onCompleted: refreshCrown()

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── HEADER & CONNECTION BAR ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: connCol.implicitHeight + 20
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: root.loaded ? "#7c3aed" : panelBorder

                ColumnLayout {
                    id: connCol
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text { text: "SQUIDLING CROWN TORI  ·  INKLING-2-MINI + 4 INDIVIDUATED EULER TORI (LIVE REMOTE)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#c4b5fd" }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            visible: root.loaded && root.crownMode === "deep-l18"
                            height: 22; width: modeTxt.implicitWidth + 14; radius: 3
                            color: Qt.rgba(0.22, 0.74, 0.97, 0.18)
                            border.width: 1; border.color: "#38bdf8"
                            Text { id: modeTxt; anchors.centerIn: parent; text: "DEEP L18..L22 · 128-MoE"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#38bdf8" }
                        }
                        Rectangle {
                            height: 22; width: stTxt.implicitWidth + 14; radius: 3
                            color: root.loaded ? Qt.rgba(0.20, 0.83, 0.60, 0.18) : "#1a1f2e"
                            border.width: 1; border.color: root.loaded ? "#34d399" : panelBorder
                            Text { id: stTxt; anchors.centerIn: parent; text: root.loaded ? "CROWN LIVE" : (root.connected ? "NO OVERLAY" : "OFFLINE"); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.loaded ? "#34d399" : textMuted }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Text { text: "ENDPOINT:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Rectangle {
                            Layout.preferredWidth: 220; Layout.preferredHeight: 26; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextInput {
                                anchors.fill: parent; anchors.margins: 5
                                text: root.serverUrl; font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                verticalAlignment: Text.AlignVCenter
                                onEditingFinished: root.serverUrl = text.trim()
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 88; Layout.preferredHeight: 26; radius: 3
                            color: "#182032"; border.width: 1; border.color: "#38bdf8"
                            Text { anchors.centerIn: parent; text: "CONNECT"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#38bdf8" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.refreshCrown() }
                        }
                        Rectangle {
                            Layout.preferredWidth: 96; Layout.preferredHeight: 26; radius: 3
                            color: root.crownEnabled ? Qt.rgba(0.20, 0.83, 0.60, 0.20) : Qt.rgba(0.97, 0.44, 0.44, 0.18)
                            border.width: 1; border.color: root.crownEnabled ? "#34d399" : "#f87171"
                            Text { anchors.centerIn: parent; text: root.crownEnabled ? "● ACTIVE" : "○ BYPASSED"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.crownEnabled ? "#34d399" : "#f87171" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushCrown({ enabled: !root.crownEnabled }) }
                        }
                        Rectangle {
                            Layout.preferredWidth: 102; Layout.preferredHeight: 26; radius: 3
                            color: root.cutLinks ? Qt.rgba(0.97, 0.44, 0.44, 0.20) : "#141a27"
                            border.width: 1; border.color: root.cutLinks ? "#f87171" : panelBorder
                            Text { anchors.centerIn: parent; text: root.cutLinks ? "● LINKS CUT" : "LINKS LIVE"; font.family: "monospace"; font.pixelSize: 9; font.bold: root.cutLinks; color: root.cutLinks ? "#f87171" : "#34d399" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushCrown({ cut_links: !root.cutLinks }) }
                        }
                        Item { Layout.fillWidth: true }
                        Text { text: root.statusMsg; font.family: "monospace"; font.pixelSize: 9; color: textMuted; elide: Text.ElideRight; Layout.maximumWidth: 360 }
                    }
                }
            }

            // ── ROW: EULER DEPTH + 4-TORUS VOICE DIAL + LATERAL HEAR MATRIX ──
            RowLayout {
                Layout.fillWidth: true
                spacing: 12

                // Left Card: Voice Dial & Euler Depth
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: vdCol.implicitHeight + 20
                    radius: Math.min(4, theme.radius)
                    color: panelBg; border.width: 1; border.color: panelBorder

                    ColumnLayout {
                        id: vdCol
                        anchors.fill: parent; anchors.margins: 10; spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "CROWN VOICE DIAL (STRANDMERGE) & EULER DEPTH"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textPrimary }
                            Item { Layout.fillWidth: true }
                            Rectangle {
                                height: 20; width: 52; radius: 3
                                color: root.mixAuto ? root.accent : "#161d2c"
                                Text { anchors.centerIn: parent; text: "AUTO"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.mixAuto ? theme.accentForeground : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushCrown({ mix_auto: true }) }
                            }
                            Rectangle {
                                height: 20; width: 52; radius: 3
                                color: "#161d2c"; border.width: 1; border.color: panelBorder
                                Text { anchors.centerIn: parent; text: "EVEN"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushCrown({ mix: [0.25, 0.25, 0.25, 0.25] }) }
                            }
                        }

                        // Euler depth pills
                        RowLayout {
                            Layout.fillWidth: true; spacing: 4
                            Text { text: "EULER LAPS:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            Repeater {
                                model: root.crownMode === "deep-l18" ? [1, 2, 3] : [1, 2, 4, 6, 8, 12]
                                delegate: Rectangle {
                                    Layout.preferredWidth: 40; Layout.preferredHeight: 22; radius: 3
                                    property bool act: root.crownPasses === modelData
                                    color: act ? Qt.rgba(0.65, 0.55, 0.98, 0.25) : "#141a27"
                                    border.width: 1; border.color: act ? "#a78bfa" : panelBorder
                                    Text { anchors.centerIn: parent; text: modelData + "×"; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? "#c4b5fd" : textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushCrown({ passes: modelData }) }
                                }
                            }
                            Item { Layout.fillWidth: true }
                            Text { text: root.crownMode === "deep-l18" ? ("5L×" + root.crownPasses + " (" + (5 * root.crownPasses) + "L/strand)") : ("Δt = 1/" + root.crownPasses); font.family: "monospace"; font.pixelSize: 9; color: "#34d399" }
                        }

                        // 4 Specialist Tori Voice Bars + Solo buttons
                        Repeater {
                            model: 4
                            delegate: RowLayout {
                                Layout.fillWidth: true; spacing: 8
                                property color c: root.selfColors[index % root.selfColors.length]
                                property double wLive: (root.lastMergeW && index < root.lastMergeW.length) ? root.lastMergeW[index] : 0.25
                                property double wDial: (root.mixWeights && index < root.mixWeights.length) ? root.mixWeights[index] : 0.25

                                Rectangle {
                                    Layout.preferredWidth: 92; Layout.preferredHeight: 22; radius: 3
                                    color: Qt.rgba(c.r, c.g, c.b, 0.16); border.width: 1; border.color: c
                                    Text { anchors.centerIn: parent; text: root.aliases[index]; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: c }
                                }

                                // Live merge_w readout bar
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 16; radius: 3
                                    color: "#0b0d12"; border.width: 1; border.color: panelBorder; clip: true
                                    Rectangle {
                                        height: parent.height
                                        width: parent.width * Math.max(0, Math.min(1, root.mixAuto ? wLive : wDial))
                                        color: Qt.rgba(c.r, c.g, c.b, 0.55)
                                    }
                                    Text {
                                        anchors.centerIn: parent
                                        text: ((root.mixAuto ? wLive : wDial) * 100).toFixed(1) + "%" + (root.mixAuto ? " (auto)" : " (dial)")
                                        font.family: "monospace"; font.pixelSize: 9; color: textPrimary
                                    }
                                }

                                Rectangle {
                                    id: soloBtn
                                    Layout.preferredWidth: 48; Layout.preferredHeight: 22; radius: 3
                                    property bool isSolo: !root.mixAuto && wDial > 0.99
                                    color: soloBtn.isSolo ? Qt.rgba(c.r, c.g, c.b, 0.28) : "#161d2c"
                                    border.width: 1; border.color: soloBtn.isSolo ? c : panelBorder
                                    Text { anchors.centerIn: parent; text: "SOLO"; font.family: "monospace"; font.pixelSize: 9; font.bold: soloBtn.isSolo; color: soloBtn.isSolo ? c : textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.pushCrown({ solo: index }) }
                                }
                            }
                        }
                    }
                }

                // Right Card: Lateral StrandLink 4x4 Hear Matrix & Live Link Mass
                Rectangle {
                    Layout.preferredWidth: 340
                    Layout.preferredHeight: vdCol.implicitHeight + 20
                    radius: Math.min(4, theme.radius)
                    color: panelBg; border.width: 1; border.color: panelBorder

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 10; spacing: 6
                        Text { text: "LATERAL STRANDLINK MASS (READER → SRC + NULL)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textPrimary }

                        GridLayout {
                            Layout.fillWidth: true
                            columns: 6
                            columnSpacing: 4
                            rowSpacing: 4

                            Text { text: ""; Layout.preferredWidth: 48 }
                            Repeater {
                                model: ["ANL", "BLD", "CRT", "SYN", "NULL"]
                                delegate: Text { text: modelData; font.family: "monospace"; font.pixelSize: 8; color: textMuted; horizontalAlignment: Text.AlignHCenter; Layout.fillWidth: true }
                            }

                            Repeater {
                                model: 24
                                delegate: Item {
                                    property int r: Math.floor(index / 6)
                                    property int c: index % 6
                                    Layout.fillWidth: c > 0
                                    Layout.preferredWidth: c === 0 ? 48 : 42
                                    Layout.preferredHeight: 22

                                    Text {
                                        visible: c === 0
                                        anchors.verticalCenter: parent.verticalCenter
                                        text: ["ANL", "BLD", "CRT", "SYN"][r]
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                        color: root.selfColors[r % 4]
                                    }

                                    Rectangle {
                                        id: cellRect
                                        visible: c > 0
                                        anchors.fill: parent; radius: 3
                                        property int src: c - 1
                                        property double mass: (c > 0 && root.lastLinkMass && r < root.lastLinkMass.length && (c - 1) < root.lastLinkMass[r].length) ? root.lastLinkMass[r][c - 1] : 0
                                        property bool isHear: (c > 0 && (c - 1) < 4 && root.hearMatrix && r < root.hearMatrix.length) ? (root.hearMatrix[r][c - 1] > 0.5) : true
                                        color: cellRect.src === r ? "#0c1018" : (cellRect.isHear ? Qt.rgba(0.65, 0.55, 0.98, Math.min(0.85, 0.08 + cellRect.mass * 1.4)) : "#26141a")
                                        border.width: 1
                                        border.color: cellRect.src === r ? "#192030" : (cellRect.isHear ? panelBorder : "#f87171")
                                        Text {
                                            anchors.centerIn: parent
                                            text: cellRect.src === r ? "—" : (cellRect.isHear ? (cellRect.mass * 100).toFixed(0) + "%" : "MUTE")
                                            font.family: "monospace"; font.pixelSize: 8
                                            color: cellRect.src === r ? "#374151" : (cellRect.isHear ? textPrimary : "#fca5a5")
                                        }
                                        MouseArea {
                                            enabled: cellRect.src >= 0 && cellRect.src < 4 && cellRect.src !== r
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                var hm = JSON.parse(JSON.stringify(root.hearMatrix))
                                                hm[r][cellRect.src] = hm[r][cellRect.src] > 0.5 ? 0 : 1
                                                root.pushCrown({ hear: hm })
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── LIVE 128-EXPERT MoE NICHE RECRUITMENT (DEEP L18..L22 ONLY) ──
            Rectangle {
                visible: root.loaded && root.crownMode === "deep-l18"
                Layout.fillWidth: true
                Layout.preferredHeight: moeCol.implicitHeight + 18
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: "#1e3a5f"

                ColumnLayout {
                    id: moeCol
                    anchors.fill: parent; anchors.margins: 9; spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "L22 128-EXPERT NVFP4 MoE NICHE RECRUITMENT (LIVE TOP-8 EXPERTS PER TORUS)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#38bdf8" }
                        Item { Layout.fillWidth: true }
                        Text { text: "DISJOINT: " + ((1.0 - root.expertOverlap) * 100).toFixed(1) + "%  (overlap " + (root.expertOverlap * 100).toFixed(1) + "%)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#34d399" }
                    }

                    GridLayout {
                        Layout.fillWidth: true; columns: 2; columnSpacing: 12; rowSpacing: 4
                        Repeater {
                            model: 4
                            delegate: RowLayout {
                                Layout.fillWidth: true; spacing: 6
                                property color c: root.selfColors[index % 4]
                                property var ids: (root.expertTopIds && index < root.expertTopIds.length) ? root.expertTopIds[index] : []
                                Text { text: root.aliases[index] + ":"; Layout.preferredWidth: 84; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: c }
                                Text {
                                    Layout.fillWidth: true
                                    text: ids.length > 0 ? ("[" + ids.join(", ") + "]") : "—"
                                    font.family: "monospace"; font.pixelSize: 9; color: textPrimary; elide: Text.ElideRight
                                }
                            }
                        }
                    }
                }
            }

            // ── LIVE INKLING CROWN-TORI PROMPT PROBE ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: prCol.implicitHeight + 20
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: prCol
                    anchors.fill: parent; anchors.margins: 10; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "LIVE INKLING-2-MINI + CROWN-TORI PROBE (COMPARE AUTO vs SOLO ANALYST/BUILDER/CRITIC/SYNTH vs BYPASS)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        Text { visible: root.probeMs > 0; text: (root.probeMs / 1000.0).toFixed(2) + "s"; font.family: "monospace"; font.pixelSize: 9; color: "#34d399" }
                    }

                    RowLayout {
                        Layout.fillWidth: true; spacing: 8
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 46; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextArea {
                                anchors.fill: parent; anchors.margins: 4
                                text: root.probePrompt
                                font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                background: null; wrapMode: TextArea.Wrap
                                onTextChanged: { if (text !== root.probePrompt) root.probePrompt = text }
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 148; Layout.preferredHeight: 46; radius: 4
                            color: root.probeRunning ? "#232a3d" : root.accent
                            Text { anchors.centerIn: parent; text: root.probeRunning ? "THINKING…" : "RUN CROWN PROBE"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.probeRunning ? textMuted : theme.accentForeground }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; enabled: !root.probeRunning; onClicked: root.sendProbe() }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 240; radius: 3
                        color: "#0b0d12"; border.width: 1; border.color: panelBorder
                        ScrollView {
                            anchors.fill: parent; anchors.margins: 8; clip: true
                            TextArea {
                                readOnly: true
                                text: root.probeOutput.length > 0 ? root.probeOutput : "Launch Squidling with --crown-tori es_runs/crown_tori_4s.safetensors and click RUN CROWN PROBE to steer Inkling-2-Mini live!"
                                font.family: "monospace"; font.pixelSize: 10; color: root.probeOutput.length > 0 ? textPrimary : textMuted
                                background: null; wrapMode: TextArea.Wrap
                            }
                        }
                    }
                }
            }
        }
    }
}
