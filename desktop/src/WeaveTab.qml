import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string accent: "#a78bfa"
    property var selfColors: ["#38bdf8", "#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#fb923c", "#2dd4bf", "#f87171", "#e879f9"]
    property int hoveredTokIdx: -1

    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"

    function sCol(k) { return selfColors[k % selfColors.length] }

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── PROMPT & ACTIONS CARD ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: promptCol.implicitHeight + 20
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: promptCol
                    anchors.fill: parent; anchors.margins: 10
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "FRONTED VOICE WEAVE  ·  PER-TOKEN SELF ATTRIBUTION AT MERGE L30"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        // Quick prompt chips
                        Repeater {
                            model: [
                                { name: "LIGHTHOUSE", text: "The lighthouse keeper opened the door and" },
                                { name: "THREE THINGS", text: "There are three things you should know before you begin." },
                                { name: "TWO VOICES", text: "Mira paused by the harbor wall. \"Did you hear that?\" she whispered." },
                                { name: "LETTER", text: "Inside the cedar box lay two iron keys and a folded note:" }
                            ]
                            delegate: Rectangle {
                                Layout.preferredHeight: 20
                                Layout.preferredWidth: chipT.implicitWidth + 12
                                radius: Math.min(3, theme.radius)
                                color: "#171e2e"; border.width: 1; border.color: panelBorder
                                Text { id: chipT; anchors.centerIn: parent; text: modelData.name; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: promptInput.text = modelData.text }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Rectangle {
                            Layout.fillWidth: true
                            Layout.preferredHeight: 42
                            radius: Math.min(4, theme.radius)
                            color: "#0b0d12"
                            border.width: 1; border.color: promptInput.activeFocus ? root.accent : panelBorder
                            TextInput {
                                id: promptInput
                                anchors.fill: parent; anchors.margins: 8
                                text: "The lighthouse keeper opened the door and"
                                font.family: "monospace"; font.pixelSize: 11; color: textPrimary
                                verticalAlignment: Text.AlignVCenter
                                selectByMouse: true
                                Keys.onReturnPressed: backend.runWeave(promptInput.text, "fronted")
                            }
                        }

                        Rectangle {
                            Layout.preferredWidth: 112; Layout.preferredHeight: 42
                            radius: Math.min(4, theme.radius)
                            color: (!backend.healthy || backend.weaveRunning) ? "#1b2233" : root.accent
                            Text {
                                anchors.centerIn: parent
                                text: backend.weaveRunning ? "WEAVING…" : "WEAVE"
                                font.family: "monospace"; font.pixelSize: 11; font.bold: true
                                color: (!backend.healthy || backend.weaveRunning) ? textMuted : theme.accentForeground
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.weaveRunning
                                onClicked: backend.runWeave(promptInput.text, "fronted")
                            }
                        }

                        Rectangle {
                            Layout.preferredWidth: 126; Layout.preferredHeight: 42
                            radius: Math.min(4, theme.radius)
                            color: "#151c2c"
                            border.width: 1; border.color: backend.compareRunning ? root.accent : panelBorder
                            Text {
                                anchors.centerIn: parent
                                text: backend.compareRunning ? "COMPARING…" : "4-WAY LESION"
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: backend.healthy ? textPrimary : textMuted
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.compareRunning
                                onClicked: backend.runCompare(promptInput.text)
                            }
                        }
                    }
                }
            }

            // ── FRONTING SHARE BAR + STATS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 62
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 10
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 12
                        Text { text: "FRONTING SHARE"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
                        Repeater {
                            model: backend.strandK
                            delegate: Row {
                                spacing: 4
                                Rectangle { width: 8; height: 8; radius: 2; anchors.verticalCenter: parent.verticalCenter; color: root.sCol(index) }
                                Text {
                                    property double sh: index < backend.weaveLeadShare.length ? backend.weaveLeadShare[index] : 0.0
                                    text: backend.selfLabel(index) + " " + Math.round(sh * 100) + "%"
                                    font.family: "monospace"; font.pixelSize: 10; color: sh > 0.01 ? textPrimary : textMuted
                                }
                            }
                        }
                        Item { Layout.fillWidth: true }
                        Text {
                            text: "SWITCHES: " + backend.weaveSwitches + "  ·  " + backend.weaveTokPerSec.toFixed(1) + " tok/s"
                            font.family: "monospace"; font.pixelSize: 10; color: root.accent
                        }
                    }

                    // Stacked horizontal fronting bar
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 10
                        radius: 2
                        color: "#1a2030"
                        clip: true
                        Row {
                            anchors.fill: parent
                            Repeater {
                                model: backend.weaveLeadShare.length
                                delegate: Rectangle {
                                    height: parent.height
                                    width: parent.width * backend.weaveLeadShare[index]
                                    color: root.sCol(index)
                                }
                            }
                        }
                    }
                }
            }

            // ── COLORED TOKEN STREAM ──
            Rectangle {
                Layout.fillWidth: true
                Layout.minimumHeight: 165
                Layout.preferredHeight: Math.max(165, tokFlow.implicitHeight + 56)
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 12
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "ATTRIBUTED CONTINUATION (HOVER ANY TOKEN FOR EXACT MERGE_W & ENTROPY)"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Item { Layout.fillWidth: true }
                        Text {
                            visible: root.hoveredTokIdx >= 0 && root.hoveredTokIdx < backend.weaveTokens.length
                            font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                            text: {
                                if (root.hoveredTokIdx < 0 || root.hoveredTokIdx >= backend.weaveTokens.length) return ""
                                var t = backend.weaveTokens[root.hoveredTokIdx]
                                var ws = t.weights || []
                                var parts = []
                                for (var i = 0; i < ws.length; ++i) parts.push("S" + i + ":" + Math.round(ws[i] * 100) + "%")
                                return "lead=S" + t.lead + "  [" + parts.join(" ") + "]  H=" + t.entropy.toFixed(2)
                            }
                        }
                    }

                    Flow {
                        id: tokFlow
                        Layout.fillWidth: true
                        spacing: 3

                        // Prompt chip
                        Rectangle {
                            visible: backend.weavePrompt.length > 0
                            height: pTxt.implicitHeight + 8
                            width: Math.min(tokFlow.width, pTxt.implicitWidth + 12)
                            radius: 3
                            color: "#181f2e"
                            Text {
                                id: pTxt
                                anchors.fill: parent; anchors.margins: 4
                                text: backend.weavePrompt
                                font.family: "monospace"; font.pixelSize: 12; color: "#94a3b8"
                                wrapMode: Text.Wrap
                            }
                        }

                        // Placeholder when empty
                        Text {
                            visible: backend.weaveTokens.length === 0
                            text: backend.healthy ? "Click WEAVE to stream a fronted continuation colored by the winning self at Merge L30." : "Click LAUNCH in the top bar to load kotodama-strands-500m on GPU."
                            font.family: "monospace"; font.pixelSize: 11; color: textMuted
                        }

                        Repeater {
                            model: backend.weaveTokens
                            delegate: Rectangle {
                                property color c: root.sCol(modelData.lead)
                                property bool isHov: root.hoveredTokIdx === index
                                height: 24
                                width: tChip.implicitWidth + 8
                                radius: 3
                                color: Qt.rgba(c.r, c.g, c.b, isHov ? 0.36 : 0.16)
                                border.width: isHov ? 1 : 0
                                border.color: c
                                Text {
                                    id: tChip
                                    anchors.centerIn: parent
                                    text: modelData.text.replace(/\n/g, "↵")
                                    font.family: "monospace"; font.pixelSize: 12
                                    color: textPrimary
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    onEntered: root.hoveredTokIdx = index
                                    onExited: if (root.hoveredTokIdx === index) root.hoveredTokIdx = -1
                                }
                            }
                        }
                    }
                }
            }

            // ── 4-WAY CAUSAL LESION COMPARISON ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: cmpCol.implicitHeight + 24
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: cmpCol
                    anchors.fill: parent; anchors.margins: 12
                    spacing: 8

                    Text { text: "4-WAY CAUSAL LESION MATRIX (IDENTICAL SEED — PLAIN vs LIVE vs CUT LINKS vs DELTAS OFF)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }

                    GridLayout {
                        Layout.fillWidth: true
                        columns: root.width >= 760 ? 2 : 1
                        columnSpacing: 8
                        rowSpacing: 8

                        Repeater {
                            model: [
                                { key: "plain",     title: "PLAIN TRUNK (NO SELVES / NO LINKS)", accentCol: "#94a3b8" },
                                { key: "live",      title: "FRONTED LIVE (LINKS + DELTAS ON)",   accentCol: "#34d399" },
                                { key: "cut",       title: "LINKS CUT (ISOLATED SELVES)",        accentCol: "#f87171" },
                                { key: "no_deltas", title: "DELTAS OFF (TRUNK PRIOR + LINKS)",   accentCol: "#fbbf24" }
                            ]
                            delegate: Rectangle {
                                Layout.fillWidth: true
                                Layout.minimumHeight: 86
                                Layout.preferredHeight: cardCol.implicitHeight + 16
                                radius: Math.min(4, theme.radius)
                                color: "#0d1017"
                                border.width: 1
                                border.color: backend.compareRuns[modelData.key] ? Qt.rgba(Qt.color(modelData.accentCol).r, Qt.color(modelData.accentCol).g, Qt.color(modelData.accentCol).b, 0.45) : panelBorder

                                ColumnLayout {
                                    id: cardCol
                                    anchors.fill: parent; anchors.margins: 8
                                    spacing: 4
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: modelData.title; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: modelData.accentCol }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            property var runObj: backend.compareRuns[modelData.key]
                                            visible: !!runObj
                                            text: runObj ? (runObj.switches + " sw") : ""
                                            font.family: "monospace"; font.pixelSize: 9; color: textMuted
                                        }
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        property var runObj: backend.compareRuns[modelData.key]
                                        text: runObj ? (runObj.prompt + runObj.generated) : "(click 4-WAY LESION above to run)"
                                        font.family: "monospace"; font.pixelSize: 11
                                        color: runObj ? textPrimary : "#4b5563"
                                        wrapMode: Text.Wrap
                                    }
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
