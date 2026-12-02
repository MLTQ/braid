import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Item {
    id: root
    property string accent: "#a78bfa"
    readonly property color panelBg: "#111622"
    readonly property color panelBorder: "#1f2636"
    readonly property color textPrimary: "#e5e7eb"
    readonly property color textMuted: "#7b8599"

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 12
        spacing: 10

        // Launch command card
        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 58
            radius: Math.min(4, theme.radius)
            color: panelBg
            border.width: 1; border.color: panelBorder

            RowLayout {
                anchors.fill: parent; anchors.margins: 10
                spacing: 8
                Text {
                    Layout.fillWidth: true
                    text: backend.launchCommand
                    font.family: "monospace"; font.pixelSize: 10; color: textMuted
                    wrapMode: Text.WrapAnywhere
                }
                Rectangle {
                    Layout.preferredWidth: 56; Layout.preferredHeight: 28
                    radius: Math.min(3, theme.radius)
                    color: "#171e2e"; border.width: 1; border.color: panelBorder
                    Text { anchors.centerIn: parent; text: "COPY"; font.family: "monospace"; font.pixelSize: 9; color: textPrimary }
                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.copyLaunchCommand() }
                }
            }
        }

        // Log header
        RowLayout {
            Layout.fillWidth: true
            Text { text: "BRAID-SERVE LOG STREAM  ·  OPENAI + STRANDS + EGV API ON :" + backend.port; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textMuted }
            Item { Layout.fillWidth: true }
            Rectangle {
                width: 58; height: 22; radius: 3
                color: "#171e2e"; border.width: 1; border.color: panelBorder
                Text { anchors.centerIn: parent; text: "CLEAR"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.clearLogs() }
            }
        }

        // Scrollable console
        Rectangle {
            Layout.fillWidth: true
            Layout.fillHeight: true
            radius: Math.min(4, theme.radius)
            color: "#0b0d12"
            border.width: 1; border.color: panelBorder

            ScrollView {
                anchors.fill: parent; anchors.margins: 8
                clip: true
                TextArea {
                    readOnly: true
                    selectByMouse: true
                    text: backend.logs.length > 0 ? backend.logs : "(Server idle — click LAUNCH in the top bar, or run braid-serve externally on port " + backend.port + ")"
                    font.family: "monospace"; font.pixelSize: 10
                    color: "#cbd5e1"
                    background: null
                    wrapMode: TextArea.WrapAnywhere
                }
            }
        }
    }
}
