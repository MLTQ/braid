import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string accent: "#a78bfa"
    property var selfColors: ["#38bdf8", "#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#fb923c", "#2dd4bf", "#f87171", "#e879f9"]
    property string selectedTarget: "0"   // "all" or "0".."K-1"

    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"

    function targetColor(t) {
        if (t === "all") return "#f8fafc"
        var idx = parseInt(t)
        return selfColors[isNaN(idx) ? 0 : (idx % selfColors.length)]
    }

    function targetLabel(t) {
        if (t === "all") return "ALL (WHOLE)"
        var idx = parseInt(t)
        return isNaN(idx) ? t : backend.selfLabel(idx)
    }

    function probeAllSelves() {
        var arr = []
        for (var k = 0; k < backend.strandK; ++k) {
            arr.push({ text: affPrompt.text, tick: 0 })
        }
        backend.runSelves("", arr, 20, -1)
    }

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 10

            // ── HEADER + BUILD BANK + PRESETS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: headCol.implicitHeight + 20
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: headCol
                    anchors.fill: parent; anchors.margins: 10
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "PER-STRAND AFFECT LAB  ·  INDEPENDENT EMOTIONAL STEERING PER SELF (L14 · L18 · L22 · L26)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        Text {
                            text: backend.affectLoaded ? "BANK READY" : "AUTO-BUILD"
                            font.family: "monospace"; font.pixelSize: 9; font.bold: true
                            color: backend.affectLoaded ? "#34d399" : "#fbbf24"
                        }
                        Rectangle {
                            height: 24; width: 118; radius: Math.min(3, theme.radius)
                            color: (!backend.healthy || backend.affectBuilding) ? "#1b2233" : root.accent
                            Text {
                                anchors.centerIn: parent
                                text: backend.affectBuilding ? "BUILDING…" : "BUILD AFFECT BANK"
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: (!backend.healthy || backend.affectBuilding) ? textMuted : theme.accentForeground
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.affectBuilding
                                onClicked: backend.buildAffectBank()
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: backend.affectMetaText; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Item { Layout.fillWidth: true }
                        Text { text: "SPAN:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Repeater {
                            model: ["uniform", "decode"]
                            delegate: Rectangle {
                                width: 58; height: 20; radius: 3
                                property bool act: backend.affectSpan === modelData
                                color: act ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.22) : "#141a27"
                                border.width: 1; border.color: act ? root.accent : panelBorder
                                Text { anchors.centerIn: parent; text: modelData.toUpperCase(); font.family: "monospace"; font.pixelSize: 8; font.bold: act; color: act ? textPrimary : textMuted }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.setAffectSpan(modelData) }
                            }
                        }
                    }

                    // One-click ensemble affect presets
                    Flow {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: "PRESETS:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; height: 22; verticalAlignment: Text.AlignVCenter }
                        Repeater {
                            model: [
                                { id: "good_bad_cop", lbl: "GOOD COP / BAD COP (S0 vs S1)" },
                                { id: "ensemble",     lbl: "POET + CURIOUS + SKEPTIC + URGENT" },
                                { id: "polarized",    lbl: "POLARIZED ROOM (± ALT)" }
                            ]
                            delegate: Rectangle {
                                height: 22; width: prL.implicitWidth + 14; radius: Math.min(3, theme.radius)
                                color: "#171e2e"; border.width: 1; border.color: panelBorder
                                Text { id: prL; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; color: "#cbd5e1" }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.applyAffectPreset(modelData.id) }
                            }
                        }
                        Rectangle {
                            height: 22; width: 76; radius: Math.min(3, theme.radius)
                            color: "#221820"; border.width: 1; border.color: "#7f1d1d"
                            Text { anchors.centerIn: parent; text: "RESET ALL"; font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.resetAffect("") }
                        }
                    }
                }
            }

            // ── STRAND SELECTOR + 8 BIPOLAR AFFECT SLIDERS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: editCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: editCol
                    anchors.fill: parent; anchors.margins: 11
                    spacing: 10

                    // Target strand strip: ALL + S0..S_{K-1}
                    Flow {
                        Layout.fillWidth: true
                        spacing: 6

                        Rectangle {
                            id: allChip
                            property bool sel: root.selectedTarget === "all"
                            property int cnt: { var _ = backend.affectMatrix; return backend.strandAffectCount("all") }
                            height: 28; width: allT.implicitWidth + 18; radius: Math.min(4, theme.radius)
                            color: sel ? Qt.rgba(0.97, 0.98, 0.99, 0.20) : "#141a27"
                            border.width: sel ? 2 : 1; border.color: sel ? "#f8fafc" : panelBorder
                            Text { id: allT; anchors.centerIn: parent; text: "ALL (WHOLE)" + (allChip.cnt > 0 ? (" [" + allChip.cnt + "]") : ""); font.family: "monospace"; font.pixelSize: 9; font.bold: allChip.sel; color: allChip.sel ? "#f8fafc" : textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.selectedTarget = "all" }
                        }

                        Repeater {
                            model: backend.strandK
                            delegate: Rectangle {
                                property string key: String(index)
                                property bool sel: root.selectedTarget === key
                                property color col: root.selfColors[index % root.selfColors.length]
                                property int cnt: { var _ = backend.affectMatrix; return backend.strandAffectCount(key) }
                                height: 28; width: sChipT.implicitWidth + 18; radius: Math.min(4, theme.radius)
                                color: sel ? Qt.rgba(col.r, col.g, col.b, 0.26) : (cnt > 0 ? Qt.rgba(col.r, col.g, col.b, 0.10) : "#141a27")
                                border.width: sel ? 2 : 1; border.color: sel || cnt > 0 ? col : panelBorder
                                Text {
                                    id: sChipT; anchors.centerIn: parent
                                    text: backend.selfLabel(index) + (cnt > 0 ? (" [" + cnt + "]") : "")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: sel || cnt > 0
                                    color: sel || cnt > 0 ? col : textMuted
                                }
                                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.selectedTarget = key }
                            }
                        }

                        Rectangle {
                            height: 28; width: 82; radius: Math.min(4, theme.radius)
                            color: "#1a1722"; border.width: 1; border.color: panelBorder
                            Text { anchors.centerIn: parent; text: "ZERO THIS"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.resetAffect(root.selectedTarget) }
                        }
                    }

                    // Active target title
                    Text {
                        text: "EDITING AFFECT FOR:  " + root.targetLabel(root.selectedTarget)
                        font.family: "monospace"; font.pixelSize: 10; font.bold: true
                        color: root.targetColor(root.selectedTarget)
                    }

                    // 8 Bipolar sliders (2 columns on wide windows)
                    GridLayout {
                        Layout.fillWidth: true
                        columns: root.width >= 820 ? 2 : 1
                        columnSpacing: 16
                        rowSpacing: 8

                        Repeater {
                            model: backend.affectAxes
                            delegate: RowLayout {
                                Layout.fillWidth: true
                                spacing: 8
                                property string axId: modelData.id
                                property double dose: { var _ = backend.affectMatrix; return backend.affectDoseFor(root.selectedTarget, axId) }

                                Column {
                                    Layout.preferredWidth: 162
                                    Text { text: modelData.name; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: modelData.color }
                                    Text { text: modelData.neg + " ↔ " + modelData.pos; font.family: "monospace"; font.pixelSize: 8; color: textMuted; elide: Text.ElideRight; width: 162 }
                                }

                                Slider {
                                    Layout.fillWidth: true
                                    from: -0.25; to: 0.25; stepSize: 0.01
                                    value: dose
                                    onMoved: backend.setAffectDose(root.selectedTarget, axId, value)
                                }

                                Text {
                                    Layout.preferredWidth: 44
                                    horizontalAlignment: Text.AlignRight
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: Math.abs(dose) >= 0.005
                                    color: Math.abs(dose) >= 0.005 ? modelData.color : textMuted
                                    text: (dose >= 0 ? "+" : "") + dose.toFixed(2)
                                }
                            }
                        }
                    }
                }
            }

            // ── LIVE PER-STRAND AFFECT PROBE ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: prbCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: prbCol
                    anchors.fill: parent; anchors.margins: 11
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "LIVE PER-STRAND AFFECT COMPARISON (SAME PROMPT ACROSS ALL SELVES + SEND TO SURPRISAL SPHERE)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textMuted }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Rectangle {
                            Layout.fillWidth: true; Layout.preferredHeight: 34; radius: Math.min(4, theme.radius)
                            color: "#0b0d12"; border.width: 1; border.color: affPrompt.activeFocus ? root.accent : panelBorder
                            TextInput {
                                id: affPrompt
                                anchors.fill: parent; anchors.margins: 7
                                text: "I knocked on the door at midnight and when she answered, I said,"
                                font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                verticalAlignment: Text.AlignVCenter; selectByMouse: true
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 132; Layout.preferredHeight: 34; radius: Math.min(4, theme.radius)
                            color: (!backend.healthy || backend.selvesRunning) ? "#1b2233" : root.accent
                            Text {
                                anchors.centerIn: parent
                                text: backend.selvesRunning ? "SAMPLING…" : "SAMPLE ALL SELVES"
                                font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                color: (!backend.healthy || backend.selvesRunning) ? textMuted : theme.accentForeground
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.selvesRunning
                                onClicked: root.probeAllSelves()
                            }
                        }
                        Rectangle {
                            Layout.preferredWidth: 114; Layout.preferredHeight: 34; radius: Math.min(4, theme.radius)
                            color: "#151c2c"; border.width: 1; border.color: panelBorder
                            Text { anchors.centerIn: parent; text: "TRACE ON SPHERE"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: backend.healthy ? "#38bdf8" : textMuted }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy && !backend.lensRunning
                                onClicked: backend.runLensTrace(affPrompt.text, 16)
                            }
                        }
                    }

                    // Parallel outputs per strand with their active affect summary
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Repeater {
                            model: backend.strandK
                            delegate: Rectangle {
                                property color col: root.selfColors[index % root.selfColors.length]
                                property var outObj: index < backend.selvesOutputs.length ? backend.selvesOutputs[index] : null
                                Layout.fillWidth: true
                                Layout.preferredHeight: oRow.implicitHeight + 12
                                radius: 3; color: "#0d1017"
                                border.width: 1; border.color: Qt.rgba(col.r, col.g, col.b, 0.35)

                                ColumnLayout {
                                    id: oRow
                                    anchors.fill: parent; anchors.margins: 6; spacing: 3
                                    RowLayout {
                                        Layout.fillWidth: true
                                        Text { text: backend.selfLabel(index); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: col }
                                        Text {
                                            font.family: "monospace"; font.pixelSize: 8; color: textMuted
                                            text: {
                                                var m = backend.affectMatrix[String(index)] || {}
                                                var ps = []
                                                for (var k in m) ps.push(k + (m[k] >= 0 ? "+" : "") + Number(m[k]).toFixed(2))
                                                return ps.length > 0 ? ("[" + ps.join(" · ") + "]") : "[neutral]"
                                            }
                                        }
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        text: (outObj && outObj.generated) ? (affPrompt.text + outObj.generated) : "(click SAMPLE ALL SELVES to hear each strand under its own affect profile)"
                                        font.family: "monospace"; font.pixelSize: 10
                                        color: (outObj && outObj.generated) ? textPrimary : "#4b5563"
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
