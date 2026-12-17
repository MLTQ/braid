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

    function sCol(k) { return selfColors[k % selfColors.length] }

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── TOP ROW: K×K HEAR MATRIX + VALUE_OFF SWITCHES ──
            GridLayout {
                Layout.fillWidth: true
                columns: root.width >= 760 ? 2 : 1
                columnSpacing: 12
                rowSpacing: 12

                // K x K strand_hear matrix card
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: hearCol.implicitHeight + 22
                    radius: Math.min(4, theme.radius)
                    color: panelBg
                    border.width: 1; border.color: panelBorder

                    ColumnLayout {
                        id: hearCol
                        anchors.fill: parent; anchors.margins: 11
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "INTER-SELF HEARING MATRIX (strand_hear)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                            Item { Layout.fillWidth: true }
                            Text { text: "row = reader, col = source"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        }

                        // Topology presets
                        Flow {
                            Layout.fillWidth: true
                            spacing: 5
                            Repeater {
                                model: [
                                    { id: "all",        label: "ALL HEAR ALL" },
                                    { id: "ring",       label: "RING" },
                                    { id: "broadcast0", label: "S0 BROADCAST" },
                                    { id: "mute0",      label: "MUTE S0" },
                                    { id: "none",       label: "ISOLATE ALL" }
                                ]
                                delegate: Rectangle {
                                    height: 22; width: pTxt.implicitWidth + 12
                                    radius: Math.min(3, theme.radius)
                                    color: "#171e2e"; border.width: 1; border.color: panelBorder
                                    Text { id: pTxt; anchors.centerIn: parent; text: modelData.label; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.setHearPreset(modelData.id) }
                                }
                            }
                        }

                        // Interactive K x K grid
                        GridLayout {
                            Layout.fillWidth: true
                            columns: backend.strandK + 1
                            columnSpacing: 4
                            rowSpacing: 4

                            // Corner cell
                            Text { text: "R \\ S"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; horizontalAlignment: Text.AlignHCenter; Layout.fillWidth: true }

                            // Column headers
                            Repeater {
                                model: backend.strandK
                                delegate: Text {
                                    text: "S" + index
                                    font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.sCol(index)
                                    horizontalAlignment: Text.AlignHCenter; Layout.fillWidth: true
                                }
                            }

                            // Rows
                            Repeater {
                                model: backend.strandK * (backend.strandK + 1)
                                delegate: Loader {
                                    property int cols: backend.strandK + 1
                                    property int r: Math.floor(index / cols)
                                    property int c: index % cols
                                    Layout.fillWidth: true
                                    Layout.preferredHeight: 28
                                    sourceComponent: c === 0 ? rowHdrComp : cellComp

                                    Component {
                                        id: rowHdrComp
                                        Item {
                                            Text {
                                                anchors.centerIn: parent
                                                text: "S" + r
                                                font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: root.sCol(r)
                                            }
                                        }
                                    }

                                    Component {
                                        id: cellComp
                                        Rectangle {
                                            property int src: c - 1
                                            property bool diag: r === src
                                            property bool canHear: {
                                                if (diag) return false
                                                if (r < backend.hearMatrix.length) {
                                                    var row = backend.hearMatrix[r]
                                                    if (src < row.length) return row[src] > 0
                                                }
                                                return true
                                            }
                                            radius: Math.min(3, theme.radius)
                                            color: diag ? "#141824" : (canHear ? Qt.rgba(Qt.color(root.sCol(src)).r, Qt.color(root.sCol(src)).g, Qt.color(root.sCol(src)).b, 0.22) : "#1d1419")
                                            border.width: 1
                                            border.color: diag ? "#1e2433" : (canHear ? root.sCol(src) : "#7f1d1d")
                                            Text {
                                                anchors.centerIn: parent
                                                text: diag ? "·" : (canHear ? "ON" : "MUTE")
                                                font.family: "monospace"; font.pixelSize: 9; font.bold: !diag
                                                color: diag ? "#374151" : (canHear ? textPrimary : "#f87171")
                                            }
                                            MouseArea {
                                                anchors.fill: parent
                                                enabled: !diag
                                                cursorShape: diag ? Qt.ArrowCursor : Qt.PointingHandCursor
                                                onClicked: backend.toggleHearCell(r, src)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Value-Off (zero link values, keep attention pattern intact) card
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: hearCol.implicitHeight + 22
                    radius: Math.min(4, theme.radius)
                    color: panelBg
                    border.width: 1; border.color: panelBorder

                    ColumnLayout {
                        anchors.fill: parent; anchors.margins: 11
                        spacing: 8

                        Text { text: "VALUE-ONLY LESION (link.value_off)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Text {
                            Layout.fillWidth: true
                            text: "Zeroes a source self's link value vectors while keeping its keys and softmax attention weights intact — tests whether attention routing or transmitted content drives transfer."
                            font.family: "monospace"; font.pixelSize: 9; color: textMuted
                            wrapMode: Text.Wrap
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Repeater {
                                model: backend.strandK
                                delegate: Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 30
                                    radius: Math.min(4, theme.radius)
                                    property bool vOff: index < backend.valueOffMask.length ? backend.valueOffMask[index] : false
                                    color: vOff ? Qt.rgba(0.97, 0.44, 0.44, 0.16) : "#141a27"
                                    border.width: 1; border.color: vOff ? "#f87171" : panelBorder
                                    RowLayout {
                                        anchors.fill: parent; anchors.leftMargin: 10; anchors.rightMargin: 10
                                        Rectangle { width: 8; height: 8; radius: 2; color: root.sCol(index) }
                                        Text { text: "SELF " + index + " VALUES"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                                        Item { Layout.fillWidth: true }
                                        Text {
                                            text: vOff ? "ZEROED (KEYS LIVE)" : "LIVE"
                                            font.family: "monospace"; font.pixelSize: 9; font.bold: vOff
                                            color: vOff ? "#f87171" : "#34d399"
                                        }
                                    }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.toggleValueOff(index) }
                                }
                            }
                        }

                        Item { Layout.fillHeight: true }
                    }
                }
            }

            // ── 6-LAYER LINK ATTENTION MASS CANVAS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 370
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 10
                    spacing: 6

                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "LIVE LINK ATTENTION MASS (% BY SOURCE + NULL SLOT Ø) ACROSS L11 · L15 · L19 · L23 · L26 · L29"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        Text { text: "Updated on every WEAVE or SELVES probe"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                    }

                    LinkMassCanvas {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        linkMass: backend.linkMass
                        strandK: backend.strandK
                        accent: root.accent
                    }
                }
            }

            Item { Layout.preferredHeight: 10 }
        }
    }
}
