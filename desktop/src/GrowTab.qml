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

    property string growMode: "domain"        // "domain" | "character" | "torus"
    property string memoryPolicy: "shared"    // "shared" | "private"
    property string baseModel: "main"
    property string outputName: "finance-physics"
    property int stage1Steps: 60
    property int stage2Steps: 50
    property int seqLen: 256
    property double lrVal: 0.0003
    property string sceneScriptText: ""
    property string torusMode: "strand"       // "strand" (multi-filament) | "torus" (pinched)
    property int torusPasses: 4
    property int torusSteps: 120
    property string torusCorpusPaths: ""
    property string torusCorpusText: ""

    ListModel {
        id: newSelvesModel
        ListElement {
            name: "Finance"
            paths: ""
            text: ""
        }
        ListElement {
            name: "Physics"
            paths: ""
            text: ""
        }
    }

    function loadFinancePhysicsDemo() {
        growMode = "domain"
        memoryPolicy = "shared"
        baseModel = "main"
        outputName = "fin-phys-demo"
        stage1Steps = 50
        stage2Steps = 40
        sceneScriptText = ""
        newSelvesModel.clear()
        newSelvesModel.append({
            name: "Finance",
            paths: "",
            text: "Black-Scholes-Merton Pricing & Greeks: Under risk-neutral measure Q, the underlying asset follows geometric Brownian motion dS_t = r S_t dt + sigma S_t dW_t. The European call price satisfies the partial differential equation dV/dt + 0.5 * sigma^2 * S^2 * d2V/dS2 + r * S * dV/dS - r * V = 0. Delta measures first-order sensitivity dV/dS; Gamma measures curvature d2V/dS2; Vega measures sensitivity to implied volatility sigma; Theta measures time decay. No-arbitrage put-call parity guarantees C - P = S - K * exp(-rT). Value-at-Risk (VaR) and Expected Shortfall quantify tail losses across correlated portfolios, while Kelly sizing balances geometric growth rate against drawdown variance."
        })
        newSelvesModel.append({
            name: "Physics",
            paths: "",
            text: "Lagrangian & Quantum Mechanics: The principle of stationary action states that a physical system evolves along a trajectory extremizing S = integral L(q, q_dot, t) dt, yielding the Euler-Lagrange equations d/dt(dL/dq_dot) - dL/dq = 0. By Noether's theorem, every continuous symmetry implies a conservation law: time translation yields energy, space translation yields momentum, and rotation yields angular momentum. In quantum mechanics, the state vector evolves via i * hbar * d|psi>/dt = H |psi>, and canonical observables satisfy [x, p] = i * hbar. In statistical mechanics, the partition function Z = sum exp(-beta * E_i) generates free energy F = -k_B T ln Z and entropy S = -dF/dT, while the Fokker-Planck equation governs probability diffusion in phase space."
        })
    }

    function loadNovelCastDemo() {
        growMode = "character"
        memoryPolicy = "private"
        baseModel = "private"
        outputName = "novel-cast-demo"
        stage1Steps = 50
        stage2Steps = 45
        newSelvesModel.clear()
        newSelvesModel.append({
            name: "Elena",
            paths: "",
            text: "Elena's POV: I never trusted clocks that chimed out of turn. Ever since the Harbor Audit vanished in November, I kept the brass cipher key sewn inside the cuff of my wool coat. When Marcus asks about the manifest, I answer with half-truths and watch his left hand—he always taps the table twice when he is hiding a telegram."
        })
        newSelvesModel.append({
            name: "Marcus",
            paths: "",
            text: "Marcus's POV: The tide chart on the wall was wrong by forty minutes, and nobody at the Admiralty cared to check. I told Elena the ledger was missing two pages, though in truth I hid page fourteen inside the barometer casing before the inspector docked at Pier Six."
        })
        sceneScriptText = "Chapter 12 — Rain hammered against the conservatory glass as the lantern flickered.\n" +
            "Elena: You're late, Marcus. Did you bring the harbor ledger?\n" +
            "Marcus: I brought it, though the last two pages were torn clean out before I reached Pier Six.\n" +
            "Elena: Then we leave before midnight. Keep your voice down—the inspector is still watching the stairs.\n" +
            "Marcus: Agreed. I'll check the barometer and meet you by the east gate."
    }

    function triggerGrow() {
        if (root.growMode === "torus") {
            backend.startTorusTrain({
                base: root.baseModel,
                output_name: root.outputName,
                mode: root.torusMode,
                passes: root.torusPasses,
                steps: root.torusSteps,
                seq_len: Math.min(root.seqLen, 256),
                lr: 0.0004,
                gate_lr: 0.004,
                grad_accum: 2,
                multiself_mix: 0.25,
                corpus_paths: root.torusCorpusPaths,
                corpus_text: root.torusCorpusText
            })
            return
        }
        var arr = []
        for (var i = 0; i < newSelvesModel.count; ++i) {
            var it = newSelvesModel.get(i)
            arr.push({ name: it.name, paths: it.paths, text: it.text })
        }
        backend.startGrow({
            base: root.baseModel,
            output_name: root.outputName,
            mode: root.growMode,
            memory_policy: root.memoryPolicy,
            new_selves: arr,
            scene_script: root.growMode === "character" ? root.sceneScriptText : "",
            stage1_steps: root.stage1Steps,
            stage2_steps: root.stage2Steps,
            lr: root.lrVal,
            seq_len: root.seqLen
        })
    }

    Connections {
        target: backend
        function onPathPicked(selfIdx, pickedPaths) {
            if (selfIdx >= 0 && selfIdx < newSelvesModel.count) {
                var existing = newSelvesModel.get(selfIdx).paths.trim()
                var merged = existing.length > 0 ? (existing + ", " + pickedPaths) : pickedPaths
                newSelvesModel.setProperty(selfIdx, "paths", merged)
            }
        }
        function onGrowChanged() {
            lossCanvas.requestPaint()
        }
    }

    ScrollView {
        anchors.fill: parent
        clip: true
        contentWidth: availableWidth

        ColumnLayout {
            width: parent.width - 24
            x: 12; y: 12
            spacing: 12

            // ── HEADER + MODE + DEMO PRESETS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: hdrCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg
                border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: hdrCol
                    anchors.fill: parent; anchors.margins: 11
                    spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text { text: "BRAID GROW  ·  ADD NEW SELVES (strands.grow_strands · STAGE 1 PRIVATE + STAGE 2 LINKS/MERGE)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary }
                        Item { Layout.fillWidth: true }
                        Rectangle {
                            height: 22; width: d1.implicitWidth + 12; radius: Math.min(3, theme.radius)
                            color: "#171e2e"; border.width: 1; border.color: panelBorder
                            Text { id: d1; anchors.centerIn: parent; text: "DEMO: FIN + PHYS"; font.family: "monospace"; font.pixelSize: 9; color: "#38bdf8" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.loadFinancePhysicsDemo() }
                        }
                        Rectangle {
                            height: 22; width: d2.implicitWidth + 12; radius: Math.min(3, theme.radius)
                            color: "#171e2e"; border.width: 1; border.color: panelBorder
                            Text { id: d2; anchors.centerIn: parent; text: "DEMO: NOVEL CAST"; font.family: "monospace"; font.pixelSize: 9; color: "#f472b6" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.loadNovelCastDemo() }
                        }
                    }

                    // Mode / Policy / Base row
                    Flow {
                        Layout.fillWidth: true
                        spacing: 10

                        // Mode toggle
                        Row {
                            spacing: 4
                            Text { text: "MODE:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; height: 24; verticalAlignment: Text.AlignVCenter }
                            Repeater {
                                model: [
                                    { id: "domain",    lbl: "DOMAIN / TEXTBOOKS" },
                                    { id: "character", lbl: "NOVEL CHARACTERS" },
                                    { id: "torus",     lbl: "EULER TORUS LOOP" }
                                ]
                                delegate: Rectangle {
                                    height: 24; width: mT.implicitWidth + 14; radius: Math.min(3, theme.radius)
                                    property bool act: root.growMode === modelData.id
                                    color: act ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.22) : "#141a27"
                                    border.width: 1; border.color: act ? root.accent : panelBorder
                                    Text { id: mT; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? textPrimary : textMuted }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            root.growMode = modelData.id
                                            if (modelData.id === "torus") {
                                                root.outputName = "euler-" + root.torusMode + "-" + root.torusPasses + "p"
                                                root.seqLen = 128
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Memory policy toggle
                        Row {
                            spacing: 4
                            Text { text: "MEMORY:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; height: 24; verticalAlignment: Text.AlignVCenter }
                            Repeater {
                                model: [{ id: "shared", lbl: "SHARED" }, { id: "private", lbl: "PRIVATE" }]
                                delegate: Rectangle {
                                    height: 24; width: pT.implicitWidth + 14; radius: Math.min(3, theme.radius)
                                    property bool act: root.memoryPolicy === modelData.id
                                    color: act ? Qt.rgba(0.20, 0.83, 0.60, 0.18) : "#141a27"
                                    border.width: 1; border.color: act ? "#34d399" : panelBorder
                                    Text { id: pT; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? "#34d399" : textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.memoryPolicy = modelData.id }
                                }
                            }
                        }

                        // Base checkpoint
                        Row {
                            spacing: 4
                            Text { text: "BASE:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; height: 24; verticalAlignment: Text.AlignVCenter }
                            Repeater {
                                model: ["main", "shared", "private", "trunk"]
                                delegate: Rectangle {
                                    height: 24; width: bT.implicitWidth + 12; radius: Math.min(3, theme.radius)
                                    property bool act: root.baseModel === modelData
                                    color: act ? Qt.rgba(Qt.color(root.accent).r, Qt.color(root.accent).g, Qt.color(root.accent).b, 0.22) : "#141a27"
                                    border.width: 1; border.color: act ? root.accent : panelBorder
                                    Text { id: bT; anchors.centerIn: parent; text: "@" + modelData; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? textPrimary : textMuted }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: root.baseModel = modelData }
                                }
                            }
                        }
                    }
                }
            }

            // ── EULER TORUS TRAINER CARD (TORUS MODE) ──
            Rectangle {
                visible: root.growMode === "torus"
                Layout.fillWidth: true
                Layout.preferredHeight: torusCardCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: "#7c3aed"

                ColumnLayout {
                    id: torusCardCol
                    anchors.fill: parent; anchors.margins: 11; spacing: 8

                    RowLayout {
                        Layout.fillWidth: true
                        Text { text: "WEIGHT-TIED EULER TOROIDAL LOOP TRAINER (Δt = 1/(N−1) · NATIVE CUDA)"; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#c4b5fd" }
                        Item { Layout.fillWidth: true }
                        Text { text: "Δt = 1/" + Math.max(1, root.torusPasses - 1) + " · L" + (root.torusMode === "strand" ? "18..29" : "10..29"); font.family: "monospace"; font.pixelSize: 9; color: "#34d399" }
                    }

                    Flow {
                        Layout.fillWidth: true
                        spacing: 12
                        Row {
                            spacing: 4
                            Text { text: "TOPOLOGY:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; height: 24; verticalAlignment: Text.AlignVCenter }
                            Repeater {
                                model: [
                                    { id: "strand", lbl: "MULTI-FILAMENT TORI (STRAND · REC)" },
                                    { id: "torus",  lbl: "PINCHED CONSENSUS (TORUS)" }
                                ]
                                delegate: Rectangle {
                                    height: 24; width: ttLbl.implicitWidth + 14; radius: 3
                                    property bool act: root.torusMode === modelData.id
                                    color: act ? Qt.rgba(0.65, 0.55, 0.98, 0.24) : "#141a27"
                                    border.width: 1; border.color: act ? "#a78bfa" : panelBorder
                                    Text { id: ttLbl; anchors.centerIn: parent; text: modelData.lbl; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? "#c4b5fd" : textMuted }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            root.torusMode = modelData.id
                                            root.outputName = "euler-" + root.torusMode + "-" + root.torusPasses + "p"
                                        }
                                    }
                                }
                            }
                        }

                        Row {
                            spacing: 4
                            Text { text: "MATCHED DEPTH N:"; font.family: "monospace"; font.pixelSize: 9; color: textMuted; height: 24; verticalAlignment: Text.AlignVCenter }
                            Repeater {
                                model: [2, 3, 4, 6, 8, 12]
                                delegate: Rectangle {
                                    height: 24; width: 36; radius: 3
                                    property bool act: root.torusPasses === modelData
                                    color: act ? Qt.rgba(0.22, 0.74, 0.97, 0.22) : "#141a27"
                                    border.width: 1; border.color: act ? "#38bdf8" : panelBorder
                                    Text { anchors.centerIn: parent; text: modelData + "×"; font.family: "monospace"; font.pixelSize: 9; font.bold: act; color: act ? "#38bdf8" : textMuted }
                                    MouseArea {
                                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                        onClicked: {
                                            root.torusPasses = modelData
                                            root.outputName = "euler-" + root.torusMode + "-" + root.torusPasses + "p"
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 28; radius: 3
                        color: "#0b0d12"; border.width: 1; border.color: panelBorder
                        TextInput {
                            anchors.fill: parent; anchors.margins: 6
                            text: root.torusCorpusPaths
                            font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                            verticalAlignment: Text.AlignVCenter
                            onTextEdited: root.torusCorpusPaths = text
                            Text { visible: parent.text.length === 0; text: "Optional corpus paths (.pdf, .md, .txt, comma-separated — blank uses project READMEs)"; font.family: "monospace"; font.pixelSize: 9; color: "#4b5563"; anchors.verticalCenter: parent.verticalCenter }
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true; Layout.preferredHeight: 62; radius: 3
                        color: "#0b0d12"; border.width: 1; border.color: panelBorder
                        ScrollView {
                            anchors.fill: parent; anchors.margins: 4; clip: true
                            TextArea {
                                text: root.torusCorpusText
                                placeholderText: "Optional inline adaptation corpus text…"
                                font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                placeholderTextColor: "#4b5563"
                                background: null; wrapMode: TextArea.Wrap
                                onTextChanged: { if (text !== root.torusCorpusText) root.torusCorpusText = text }
                            }
                        }
                    }
                }
            }

            // ── NEW SELVES LIST ──
            RowLayout {
                visible: root.growMode !== "torus"
                Layout.fillWidth: true
                Text { text: "NEW SELVES TO GROW (SUPPORTS .PDF TEXTBOOKS, .MD, .TXT, .JSONL, DIRECTORIES, OR INLINE PASTE)"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: textMuted }
                Item { Layout.fillWidth: true }
                Rectangle {
                    height: 24; width: 92; radius: Math.min(3, theme.radius)
                    color: "#151d2e"; border.width: 1; border.color: root.accent
                    Text { anchors.centerIn: parent; text: "+ ADD SELF"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: root.accent }
                    MouseArea {
                        anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            if (newSelvesModel.count < 4)
                                newSelvesModel.append({ name: "Self" + (backend.strandK + newSelvesModel.count), paths: "", text: "" })
                        }
                    }
                }
            }

            ColumnLayout {
                visible: root.growMode !== "torus"
                Layout.fillWidth: true
                spacing: 8

                Repeater {
                    model: newSelvesModel
                    delegate: Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: nsCol.implicitHeight + 18
                        radius: Math.min(4, theme.radius)
                        color: panelBg
                        property color col: root.selfColors[(backend.strandK + index) % root.selfColors.length]
                        border.width: 1; border.color: Qt.rgba(col.r, col.g, col.b, 0.45)

                        ColumnLayout {
                            id: nsCol
                            anchors.fill: parent; anchors.margins: 9
                            spacing: 6

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8
                                Rectangle {
                                    width: 34; height: 24; radius: 3
                                    color: Qt.rgba(col.r, col.g, col.b, 0.22)
                                    Text { anchors.centerIn: parent; text: "+S" + (backend.strandK + index); font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: col }
                                }
                                Rectangle {
                                    Layout.preferredWidth: 140; Layout.preferredHeight: 26; radius: 3
                                    color: "#0b0d12"; border.width: 1; border.color: panelBorder
                                    TextInput {
                                        anchors.fill: parent; anchors.margins: 5
                                        text: model.name
                                        font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        onTextEdited: newSelvesModel.setProperty(index, "name", text)
                                    }
                                }
                                Text { text: "PATH(S):"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                                Rectangle {
                                    Layout.fillWidth: true; Layout.preferredHeight: 26; radius: 3
                                    color: "#0b0d12"; border.width: 1; border.color: panelBorder
                                    TextInput {
                                        anchors.fill: parent; anchors.margins: 5
                                        text: model.paths
                                        font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                        verticalAlignment: Text.AlignVCenter; selectByMouse: true
                                        onTextEdited: newSelvesModel.setProperty(index, "paths", text)
                                    }
                                    Text {
                                        visible: model.paths.length === 0
                                        anchors.verticalCenter: parent.verticalCenter; anchors.left: parent.left; anchors.leftMargin: 6
                                        text: "~/Documents/PDFs  or  book1.pdf, notes.md"
                                        font.family: "monospace"; font.pixelSize: 9; color: "#4b5563"
                                    }
                                }
                                Rectangle {
                                    width: 48; height: 26; radius: 3
                                    color: "#151d2e"; border.width: 1; border.color: panelBorder
                                    Text { anchors.centerIn: parent; text: "FOLDER"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: "#38bdf8" }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.pickPathForSelf(index, true) }
                                }
                                Rectangle {
                                    width: 42; height: 26; radius: 3
                                    color: "#151d2e"; border.width: 1; border.color: panelBorder
                                    Text { anchors.centerIn: parent; text: "FILES"; font.family: "monospace"; font.pixelSize: 8; font.bold: true; color: textPrimary }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.pickPathForSelf(index, false) }
                                }
                                Rectangle {
                                    visible: newSelvesModel.count > 1
                                    width: 24; height: 24; radius: 3
                                    color: "#22151a"; border.width: 1; border.color: "#7f1d1d"
                                    Text { anchors.centerIn: parent; text: "×"; font.family: "monospace"; font.pixelSize: 11; color: "#fca5a5" }
                                    MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: newSelvesModel.remove(index) }
                                }
                            }

                            // Optional inline paste text
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 60; radius: 3
                                color: "#0b0d12"; border.width: 1; border.color: panelBorder
                                ScrollView {
                                    anchors.fill: parent; anchors.margins: 4; clip: true
                                    TextArea {
                                        text: model.text
                                        placeholderText: "Optional inline paste: paste textbook excerpts, character POV notes, or backstory…"
                                        font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                        placeholderTextColor: "#4b5563"
                                        background: null; wrapMode: TextArea.Wrap
                                        onTextChanged: { if (text !== model.text) newSelvesModel.setProperty(index, "text", text) }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // ── OPTIONAL MULTI-CHARACTER SCENE SCRIPT (CHARACTER MODE) ──
            Rectangle {
                visible: root.growMode === "character"
                Layout.fillWidth: true
                Layout.preferredHeight: 132
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: panelBorder

                ColumnLayout {
                    anchors.fill: parent; anchors.margins: 10; spacing: 6
                    Text { text: "MULTI-CHARACTER SCENE SCRIPT (STAGE 2 TICK-CLOCK LINKS — 'Name: line', SEPARATE SCENES WITH '---')"; font.family: "monospace"; font.pixelSize: 9; font.bold: true; color: "#f472b6" }
                    Rectangle {
                        Layout.fillWidth: true; Layout.fillHeight: true; radius: 3
                        color: "#0b0d12"; border.width: 1; border.color: panelBorder
                        ScrollView {
                            anchors.fill: parent; anchors.margins: 4; clip: true
                            TextArea {
                                text: root.sceneScriptText
                                placeholderText: "Narrator opening (tick -1 trunk)\nElena: \"Did you bring the ledger?\"\nMarcus: \"Yes, though two pages are missing.\""
                                font.family: "monospace"; font.pixelSize: 10; color: textPrimary
                                placeholderTextColor: "#4b5563"
                                background: null; wrapMode: TextArea.Wrap
                                onTextChanged: { if (text !== root.sceneScriptText) root.sceneScriptText = text }
                            }
                        }
                    }
                }
            }

            // ── TRAINING CONTROLS & LIVE PROGRESS ──
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: runCol.implicitHeight + 22
                radius: Math.min(4, theme.radius)
                color: panelBg; border.width: 1; border.color: panelBorder

                ColumnLayout {
                    id: runCol
                    anchors.fill: parent; anchors.margins: 11; spacing: 10

                    GridLayout {
                        Layout.fillWidth: true
                        columns: 5
                        columnSpacing: 8
                        rowSpacing: 3

                        Text { text: "OUTPUT CHECKPOINT"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Text { text: "STAGE 1 STEPS"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Text { text: "STAGE 2 STEPS"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Text { text: "SEQ LEN"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }
                        Text { text: "LR"; font.family: "monospace"; font.pixelSize: 9; color: textMuted }

                        Rectangle {
                            Layout.fillWidth: true; Layout.minimumWidth: 140; Layout.preferredHeight: 28; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextInput { anchors.fill: parent; anchors.margins: 6; text: root.outputName; font.family: "monospace"; font.pixelSize: 10; color: textPrimary; verticalAlignment: Text.AlignVCenter; onTextEdited: root.outputName = text }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.minimumWidth: 80; Layout.preferredHeight: 28; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextInput { anchors.fill: parent; anchors.margins: 6; text: String(root.stage1Steps); font.family: "monospace"; font.pixelSize: 10; color: textPrimary; verticalAlignment: Text.AlignVCenter; onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) root.stage1Steps = Math.max(0, v) } }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.minimumWidth: 80; Layout.preferredHeight: 28; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextInput { anchors.fill: parent; anchors.margins: 6; text: String(root.stage2Steps); font.family: "monospace"; font.pixelSize: 10; color: textPrimary; verticalAlignment: Text.AlignVCenter; onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) root.stage2Steps = Math.max(0, v) } }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.minimumWidth: 76; Layout.preferredHeight: 28; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextInput { anchors.fill: parent; anchors.margins: 6; text: String(root.seqLen); font.family: "monospace"; font.pixelSize: 10; color: textPrimary; verticalAlignment: Text.AlignVCenter; onEditingFinished: { var v = parseInt(text); if (!isNaN(v)) root.seqLen = Math.max(64, Math.min(1024, v)) } }
                        }
                        Rectangle {
                            Layout.fillWidth: true; Layout.minimumWidth: 84; Layout.preferredHeight: 28; radius: 3
                            color: "#0b0d12"; border.width: 1; border.color: panelBorder
                            TextInput { anchors.fill: parent; anchors.margins: 6; text: String(root.lrVal); font.family: "monospace"; font.pixelSize: 10; color: textPrimary; verticalAlignment: Text.AlignVCenter; onEditingFinished: { var v = parseFloat(text); if (!isNaN(v)) root.lrVal = v } }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10

                        Rectangle {
                            Layout.preferredWidth: 164; Layout.preferredHeight: 34; radius: Math.min(4, theme.radius)
                            color: backend.growRunning ? "#2b1920" : (backend.healthy ? root.accent : "#1b2233")
                            border.width: backend.growRunning ? 1 : 0; border.color: "#f87171"
                            Text {
                                anchors.centerIn: parent
                                text: backend.growRunning ? "CANCEL" : (root.growMode === "torus" ? "TRAIN EULER TORUS" : "GROW & TRAIN")
                                font.family: "monospace"; font.pixelSize: 10; font.bold: true
                                color: backend.growRunning ? "#f87171" : (backend.healthy ? theme.accentForeground : textMuted)
                            }
                            MouseArea {
                                anchors.fill: parent; cursorShape: Qt.PointingHandCursor
                                enabled: backend.healthy
                                onClicked: backend.growRunning ? backend.cancelGrow() : root.triggerGrow()
                            }
                        }

                        // Progress bar + status
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            RowLayout {
                                Layout.fillWidth: true
                                Text {
                                    text: backend.growStage.toUpperCase() + (backend.growLoss > 0 ? ("  ·  loss " + backend.growLoss.toFixed(3)) : "")
                                    font.family: "monospace"; font.pixelSize: 9; font.bold: true
                                    color: backend.growStage === "done" ? "#34d399" : (backend.growStage === "error" ? "#f87171" : root.accent)
                                }
                                Item { Layout.fillWidth: true }
                                Text { text: backend.growMessage; font.family: "monospace"; font.pixelSize: 9; color: textMuted; elide: Text.ElideRight; Layout.maximumWidth: 460 }
                            }
                            Rectangle {
                                Layout.fillWidth: true; Layout.preferredHeight: 6; radius: 3; color: "#1a2030"; clip: true
                                Rectangle {
                                    height: parent.height
                                    width: backend.growTotal > 0 ? parent.width * Math.min(1.0, backend.growStep / backend.growTotal) : 0
                                    color: backend.growStage === "done" ? "#34d399" : root.accent
                                }
                            }
                        }

                        // 1-click load grown model when ready
                        Rectangle {
                            visible: backend.growLastOutput.length > 0 && !backend.growRunning
                            Layout.preferredWidth: loadLbl.implicitWidth + 18; Layout.preferredHeight: 34; radius: Math.min(4, theme.radius)
                            color: Qt.rgba(0.20, 0.83, 0.60, 0.20); border.width: 1; border.color: "#34d399"
                            Text { id: loadLbl; anchors.centerIn: parent; text: "LOAD " + backend.growLastOutput; font.family: "monospace"; font.pixelSize: 10; font.bold: true; color: "#34d399" }
                            MouseArea { anchors.fill: parent; cursorShape: Qt.PointingHandCursor; onClicked: backend.loadLocalModel(backend.growLastOutput) }
                        }
                    }

                    Text {
                        visible: backend.growError.length > 0
                        Layout.fillWidth: true
                        text: backend.growError
                        font.family: "monospace"; font.pixelSize: 9; color: "#fca5a5"
                        wrapMode: Text.Wrap
                    }

                    // Live training loss sparkline (Stage 1 cyan, Stage 2 emerald)
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 68
                        radius: 3
                        color: "#0b0d12"
                        border.width: 1; border.color: panelBorder

                        Canvas {
                            id: lossCanvas
                            anchors.fill: parent
                            anchors.margins: 6
                            onPaint: {
                                var ctx = getContext("2d")
                                ctx.clearRect(0, 0, width, height)
                                var hist = backend.growHistory || []
                                if (hist.length < 2) {
                                    ctx.fillStyle = "#4b5563"
                                    ctx.font = "10px monospace"
                                    ctx.fillText("Live loss curve (Stage 1 private deltas = cyan · Stage 2 links & merge = emerald)", 4, height / 2 + 3)
                                    return
                                }
                                var mn = 1e9, mx = -1e9
                                for (var i = 0; i < hist.length; ++i) {
                                    var v = hist[i].loss
                                    if (v < mn) mn = v
                                    if (v > mx) mx = v
                                }
                                if (mx - mn < 0.05) { mx = mn + 0.05 }
                                for (var k = 1; k < hist.length; ++k) {
                                    var x0 = ((k - 1) / (hist.length - 1)) * width
                                    var y0 = height - ((hist[k - 1].loss - mn) / (mx - mn)) * (height - 8) - 4
                                    var x1 = (k / (hist.length - 1)) * width
                                    var y1 = height - ((hist[k].loss - mn) / (mx - mn)) * (height - 8) - 4
                                    ctx.strokeStyle = hist[k].stage === "stage2" ? "#34d399" : "#38bdf8"
                                    ctx.lineWidth = 2
                                    ctx.beginPath()
                                    ctx.moveTo(x0, y0)
                                    ctx.lineTo(x1, y1)
                                    ctx.stroke()
                                }
                                ctx.fillStyle = "#94a3b8"
                                ctx.font = "9px monospace"
                                ctx.fillText("min " + mn.toFixed(2) + " · max " + mx.toFixed(2), width - 122, 10)
                            }
                        }
                    }
                }
            }

            Item { Layout.preferredHeight: 10 }
        }
    }
}
