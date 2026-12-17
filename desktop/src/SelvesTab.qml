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

    property string trunkText: ""
    property var selfTexts: [
        "Mira: I left the key under the blue pot.",
        "Tomas: The train to the coast leaves at noon.",
        "Ana: My sister plays the cello on Sundays.",
        "Wren: Where did Mira leave the key? Under the",
        "Nova: Where did Mira leave the key? Under the"
    ]
    property var selfTicks: [0, 0, 0, 0, 0]

    function sCol(k) { return selfColors[k % selfColors.length] }

    function applyPreset(kind) {
        if (kind === "key_t0") {
            trunkText = ""
            selfTexts = [
                "Mira: I left the key under the blue pot.",
                "Tomas: The train to the coast leaves at noon.",
                "Ana: My sister plays the cello on Sundays.",
                "Wren: Where did Mira leave the key? Under the",
                "Nova: Where did Mira leave the key? Under the"
            ]
            selfTicks = [0, 0, 0, 0, 0]
        } else if (kind === "key_t1") {
            trunkText = ""
            selfTexts = [
                "Mira: I left the key under the blue pot.",
                "Tomas: The train to the coast leaves at noon.",
                "Ana: My sister plays the cello on Sundays.",
                "Wren: Where did Mira leave the key? Under the",
                "Nova: Where did Mira leave the key? Under the"
            ]
            selfTicks = [0, 0, 0, 1, 1]
        } else if (kind === "secret_code") {
            trunkText = "Field log — all operatives report separately.\n"
            selfTexts = [
                "S0 private note: The vault password is amber glass.",
                "S1 private note: The weather on the ridge is clearing.",
                "S2 private note: We arrived twenty minutes before dawn.",
                "S3 question: What was the vault password? It is",
                "S4 question: What was the vault password? It is"
            ]
            selfTicks = [0, 0, 0, 0, 0]
        } else if (kind === "forked_story") {
            trunkText = "The lighthouse keeper opened the heavy iron door and stepped out into the salt wind. "
            selfTexts = [
                "A lantern swung from the pier below, signaling",
                "He heard footsteps on the spiral stairs behind",
                "Across the bay, the foghorn sounded twice and",
                "Wait—what did the others notice outside? The",
                "Listening closely to the others, he realized the"
            ]
            selfTicks = [0, 0, 0, 1, 1]
        }
        trunkInput.text = trunkText
        selvesRep.model = 0
        selvesRep.model = backend.strandK
    }

    function launchProbe(genToks) {
        var arr = []
        for (var i = 0; i < backend.strandK; ++i) {
            arr.push({ text: selfTexts[i] || "", tick: selfTicks[i] || 0 })
        }
        backend.runSelves(trunkInput.text, arr, genToks, -1)
    }

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── HEADER + PRESETS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: headCol.implicitHeight + 20
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: headCol
                    anchors.fill: parent; anchors.margins: 10
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "MULTI-SELF MEMORY LAB  ·  PARALLEL STREAMS & CROSS-SELF RECALL"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        Repeater {
                            model: [
                                { id: "key_t0",       label: "BLUE POT (TICK 0)" },
                                { id: "key_t1",       label: "BLUE POT (TICK 0→1)" },
                                { id: "secret_code",  label: "VAULT SECRET" },
                                { id: "forked_story", label: "FORKED TRUNK" }
                            ]
                            delegate: Rectangle {
                                Layout.preferredHeight: 22
                                Layout.preferredWidth: pLbl.implicitWidth + 12
                                radius: Math.min(3, theme.radius)
                                color: "#171e2e"; border.width: 1; border.color: panelBorder
                                Text { id: pLbl; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.applyPreset(modelData.id) }
                            }
                        }
                    }

                    // Shared trunk input (tick -1)
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "SHARED TRUNK (tick -1):"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 30
                            radius: Math.min(4, theme.radius)
                            color: "#0b0d12"; border.width: 1; border.color: trunkInput.activeFocus ? root.accent : panelBorder
                            TextInput {
                                id: trunkInput
                                anchors.fill: parent; anchors.margins: 6
                                text: root.trunkText
                                font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                verticalAlignment: Text.AlignVCenter
                                selectByMouse: true
                            }
                        }

                        Rectangle {
                            Layout.preferredWidth: 112; Layout.preferredHeight: 30
                            radius: Math.min(4, theme.radius)
                            color: (!backend.healthy || backend.selvesRunning) ? "#1b2233" : root.accent
                            Text {
                                anchors.centerIn: parent
                                text: backend.selvesRunning ? "PROBING…" : "PROBE LOGITS"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: (!backend.healthy || backend.selvesRunning) ? textMuted : theme.accentForeground
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.selvesRunning
                                onClicked: root.launchProbe(0)
                            }
                        }

                        Rectangle {
                            Layout.preferredWidth: 116; Layout.preferredHeight: 30
                            radius: Math.min(4, theme.radius)
                            color: "#151c2c"; border.width: 1; border.color: panelBorder
                            Text {
                                anchors.centerIn: parent
                                text: "CONTINUE (+16)"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: backend.healthy ? textPrimary : textMuted
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.selvesRunning
                                onClicked: root.launchProbe(16)
                            }
                        }
                    }

                    Text {
                        text: "Tip: Try BLUE POT (TICK 0) with LINKS LIVE → watch S3 predict ' blue'! Then hit L (LINKS CUT) or switch revision to PRIVATE and re-probe."
                        font.family: "monospace"; font.pixelSize: 9; color: "#64748b"
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                    }
                }
            }

            // ── K PARALLEL SELF CARDS ──
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 8

                Repeater {
                    id: selvesRep
                    model: backend.strandK
                    delegate: Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: sCardCol.implicitHeight + 18
                        radius: Math.min(4, theme.radius)
                        color: panelBg
                        border.width: 1
                        border.color: Qt.rgba(Qt.color(root.sCol(index)).r, Qt.color(root.sCol(index)).g, Qt.color(root.sCol(index)).b, 0.42)

                        property int sIdx: index
                        property var outObj: index < backend.selvesOutputs.length ? backend.selvesOutputs[index] : null

                        ColumnLayout {
                            id: sCardCol
                            anchors.fill: parent; anchors.margins: 9
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8
                                Rectangle {
                                    width: 84; height: 22; radius: Math.min(3, theme.radius)
                                    color: Qt.rgba(Qt.color(root.sCol(sIdx)).r, Qt.color(root.sCol(sIdx)).g, Qt.color(root.sCol(sIdx)).b, 0.22)
                                    Text {
                                        anchors.fill: parent; anchors.leftMargin: 4; anchors.rightMargin: 4
                                        horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter
                                        elide: Text.ElideRight
                                        text: backend.selfLabel(sIdx)
                                        font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.sCol(sIdx)
                                    }
                                }

                                // Private text input
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 28
                                    radius: Math.min(3, theme.radius)
                                    color: "#0b0d12"; border.width: 1; border.color: panelBorder
                                    TextInput {
                                        anchors.fill: parent; anchors.margins: 6
                                        Component.onCompleted: text = sIdx < root.selfTexts.length ? root.selfTexts[sIdx] : ""
                                        font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                        verticalAlignment: Text.AlignVCenter
                                        selectByMouse: true
                                        onTextEdited: {
                                            var copy = root.selfTexts.slice()
                                            while (copy.length <= sIdx) copy.push("")
                                            copy[sIdx] = text
                                            root.selfTexts = copy
                                        }
                                    }
                                }

                                // Tick selector (0 / 1 / 2)
                                Text { text: "TICK"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                Repeater {
                                    model: [0, 1, 2]
                                    delegate: Rectangle {
                                        width: 22; height: 22; radius: 3
                                        property int curT: sIdx < root.selfTicks.length ? root.selfTicks[sIdx] : 0
                                        color: curT === modelData ? root.sCol(sIdx) : "#141a27"
                                        border.width: 1; border.color: curT === modelData ? root.sCol(sIdx) : panelBorder
                                        Text {
                                            anchors.centerIn: parent
                                            text: String(modelData)
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: curT === modelData
                                            color: curT === modelData ? "#0b0d12" : textMuted
                                        }
                                        MouseArea {
                                            anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                var copy = root.selfTicks.slice()
                                                while (copy.length <= sIdx) copy.push(0)
                                                copy[sIdx] = modelData
                                                root.selfTicks = copy
                                            }
                                        }
                                    }
                                }
                            }

                            // Top-K next-token distribution bar
                            Flow {
                                visible: outObj && outObj.top_k && outObj.top_k.length > 0
                                Layout.fillWidth: true
                                spacing: 4
                                Text {
                                    text: outObj ? ("H=" + outObj.entropy.toFixed(2) + "  TOP:") : ""
                                    font.family: "monospace"; font.pixelSize: 9; color: textMuted
                                    height: 22; verticalAlignment: Text.AlignVCenter
                                }
                                Repeater {
                                    model: (outObj && outObj.top_k) ? outObj.top_k : []
                                    delegate: Rectangle {
                                        height: 22
                                        width: tkLbl.implicitWidth + 12
                                        radius: 3
                                        property double p: modelData.prob
                                        color: Qt.rgba(Qt.color(root.sCol(sIdx)).r, Qt.color(root.sCol(sIdx)).g, Qt.color(root.sCol(sIdx)).b, Math.min(0.45, 0.08 + p * 0.9))
                                        border.width: index === 0 ? 1 : 0
                                        border.color: root.sCol(sIdx)
                                        Text {
                                            id: tkLbl
                                            anchors.centerIn: parent
                                            text: JSON.stringify(modelData.token) + " " + Math.round(p * 100) + "%"
                                            font.family: "monospace"; font.pixelSize: 9; color: textPrimary
                                        }
                                    }
                                }
                            }

                            // Optional parallel continuation
                            Rectangle {
                                visible: outObj && outObj.generated && outObj.generated.length > 0
                                Layout.fillWidth: true
                                Layout.preferredHeight: genOutTxt.implicitHeight + 10
                                radius: 3
                                color: "#0d1017"
                                Text {
                                    id: genOutTxt
                                    anchors.fill: parent; anchors.margins: 5
                                    text: outObj ? ("→ " + outObj.generated) : ""
                                    font.family: "monospace"; font.pixelSize: 10; color: "#cbd5e1"
                                    wrapMode: Text.Wrap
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
