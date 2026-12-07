extends LabBase
## Lab 5.4: Vision-Language Model (VLM — LLaVA / Qwen-VL / MedVLM)
## Interactive Vision Encoder -> Projector (MLP vs Q-Former Token Compression) -> Unified LLM Sequence
## Click any generated clinical report token to illuminate its cross-modal attended image patches!

const PROJ_MODES: Array = [
	{"name": "Linear MLP 投影（1:1 全保留）", "vis_tokens": 36, "ratio": 1.0, "desc": "LLaVA 路线：保留全部高清病灶细节，但占用更多上下文 Token"},
	{"name": "Q-Former / 池化压缩（4× 压缩）", "vis_tokens": 9,  "ratio": 4.0, "desc": "Qwen-VL / BLIP-2 路线：用少量查询压缩视觉 Token，推理大幅提速"},
]

const REPORT_TOKENS: Array = [
	{"tok": "右肺上叶", "focus": Vector2(0.70, 0.34), "rad": 0.22, "col": Palette.CYAN,    "note": "聚焦右上肺解剖定位区域"},
	{"tok": "可见",     "focus": Vector2(0.50, 0.45), "rad": 0.42, "col": Palette.TEXT_MUTED, "note": "全局扫描胸廓背景"},
	{"tok": "毛刺结节", "focus": Vector2(0.68, 0.36), "rad": 0.14, "col": Palette.CORAL,   "note": "强聚焦右上肺高密度毛刺病灶核心"},
	{"tok": "心影大小", "focus": Vector2(0.50, 0.62), "rad": 0.18, "col": Palette.GOLD,    "note": "注意力精准切换至纵隔心影轮廓"},
	{"tok": "未见积液", "focus": Vector2(0.28, 0.72), "rad": 0.20, "col": Palette.EMERALD, "note": "检查双侧肋膈角是否锐利无积液"},
	{"tok": "建议随访", "focus": Vector2(0.68, 0.36), "rad": 0.25, "col": Palette.VIOLET,  "note": "综合病灶形态与语言先验给出临床建议"},
]

var _proj_idx: int = 0
var _active_tok: int = 2   # default "毛刺结节"
var _pulse: float = 0.0
var _tok_rects: Array = []

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _proj_opt: OptionButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_26"


func get_lab_title() -> String:
	return "5.4 多模态大模型 VLM · 视觉投影桥与看图写报告溯源"


func _ready() -> void:
	_build_ui()
	_update_formula()
	_update_status()


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 12)
	add_child(hbox)

	var canvas_panel := PanelContainer.new()
	canvas_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	canvas_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	canvas_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(canvas_panel)

	_canvas = Control.new()
	_canvas.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	_canvas.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_canvas.draw.connect(_on_canvas_draw)
	_canvas.gui_input.connect(_on_canvas_input)
	canvas_panel.add_child(_canvas)

	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(288, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Palette.PANEL_BG, Palette.PANEL_BORDER, 10, 1))
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	side_panel.add_child(scroll)

	var col := VBoxContainer.new()
	col.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	col.add_theme_constant_override("separation", 10)
	scroll.add_child(col)

	col.add_child(Palette.make_section_header(
		"视觉投影桥 Projector",
		Palette.CYAN,
		"如何把「眼睛」接上「大脑 LLM」？",
		"ViT 提取出的图像特征和语言模型的词向量不在同一坐标系，需要一块 Projector 翻译桥对齐维度。",
		"[b][color=#38BDF8]一、LLaVA / MedVLM 三段式架构[/color][/b]\n" +
		"1. [b]Vision Encoder（ViT）[/b]：把医学图像切成 Patch 特征。\n" +
		"2. [b]Projector（投影桥）[/b]：把视觉特征翻译成 LLM 能看懂的「视觉词向量 H_v」。\n" +
		"3. [b]统一自回归 LLM[/b]：把 [视觉词] + [临床提问] 拼在同一条序列里，逐词生成放射报告！\n\n" +
		"[b][color=#FBBF24]二、跨模态注意力溯源[/color][/b]\n" +
		"点击下方报告中任意词语，即可反向看到 LLM 在生成该词时正紧盯着 CT 图像的哪几块 Patch！"
	))

	_proj_opt = Palette.make_option_button()
	for i in range(PROJ_MODES.size()):
		_proj_opt.add_item(str(PROJ_MODES[i]["name"]), i)
	_proj_opt.selected = _proj_idx
	_proj_opt.item_selected.connect(func(idx: int) -> void:
		_proj_idx = idx
		_update_formula()
		_update_status()
		pulse_symbol("proj", 0.55)
		_canvas.queue_redraw()
	)
	col.add_child(_proj_opt)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "下一报告词"
	step_btn.focus_mode = Control.FOCUS_NONE
	step_btn.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	step_btn.pressed.connect(step_forward)
	btn_row.add_child(step_btn)

	var rst_btn := Button.new()
	rst_btn.text = "重置"
	rst_btn.focus_mode = Control.FOCUS_NONE
	rst_btn.pressed.connect(reset_lab)
	btn_row.add_child(rst_btn)

	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停演示" if v else "▶ 自动演示"
	)
	col.add_child(_auto_btn)

	var sp_panel := PanelContainer.new()
	sp_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(Color(0.06, 0.09, 0.16, 0.92), Palette.PANEL_BORDER, 8, 1))
	col.add_child(sp_panel)

	_status_lbl = Label.new()
	_status_lbl.add_theme_font_size_override("font_size", 12)
	_status_lbl.add_theme_color_override("font_color", Palette.TEXT_MAIN)
	_status_lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	sp_panel.add_child(_status_lbl)


func _process(delta: float) -> void:
	_pulse += delta * 2.5
	if _auto_demo:
		_auto_timer += delta
		if _auto_timer >= 1.25:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	_active_tok = (_active_tok + 1) % REPORT_TOKENS.size()
	pulse_symbol("llm", 0.5)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_proj_idx = 0
	_proj_opt.selected = 0
	_active_tok = 2
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	var pm: Dictionary = PROJ_MODES[_proj_idx]
	var rt: Dictionary = REPORT_TOKENS[_active_tok]
	_status_lbl.text = "投影方案：%s\n注入 LLM 的视觉 Token 数：%d（压缩 %.0f×）\n当前溯源报告词：「%s」\n跨模态注视：%s" % [
		pm["name"], int(pm["vis_tokens"]), float(pm["ratio"]), rt["tok"], rt["note"]
	]


func _update_formula() -> void:
	var pm: Dictionary = PROJ_MODES[_proj_idx]
	var tokens: Array = [
		{"key": "proj", "text": "H_v = W_proj · ViT(X_img),    ", "color": Palette.HEX_GOLD},
		{"key": "llm", "text": "P(y_t | X_img, X_q, y_{<t}) = LLM([H_v ; H_q ; y_{<t}])", "color": Palette.HEX_CYAN},
	]
	var sub := "Vis_Tokens = %d (%.0fx compress)  |  Active Report Token = #%d" % [
		int(pm["vis_tokens"]), float(pm["ratio"]), _active_tok + 1
	]
	var detail := "[b][color=#38BDF8]视觉词与文本词在 LLM 里平起平坐[/color][/b]\n" + \
		"投影桥 W_proj 把视觉特征维度对齐到语言模型隐藏维 d_model 后，直接拼接在文本提示词前面送入自回归 Transformer；模型生成每个临床报告词时，都通过自注意力直接回看对应的影像 Patch！"
	emit_formula("VLM · 视觉投影桥与统一自回归", tokens, sub, "", "将图像编码投影为视觉 Token 拼入 LLM 序列，实现看图问答与病灶溯源。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var mb := event as InputEventMouseButton
		for i in range(_tok_rects.size()):
			var r: Rect2 = _tok_rects[i]
			if r.has_point(mb.position):
				_active_tok = i
				_update_formula()
				_update_status()
				_canvas.queue_redraw()
				return
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return

	var pad := 16.0
	var pm: Dictionary = PROJ_MODES[_proj_idx]
	var rt: Dictionary = REPORT_TOKENS[_active_tok]
	var focus: Vector2 = rt["focus"]
	var rad: float = float(rt["rad"])
	var rcol: Color = rt["col"]

	# --- Top Architecture Ribbon: ViT -> Projector -> Unified LLM ---
	var pipe_y := 16.0
	var pipe_h := 54.0
	var uw := sz.x - pad * 2.0
	var b1 := Rect2(pad, pipe_y, uw * 0.24, pipe_h)
	var b2 := Rect2(pad + uw * 0.30, pipe_y, uw * 0.28, pipe_h)
	var b3 := Rect2(pad + uw * 0.64, pipe_y, uw * 0.36, pipe_h)

	_canvas.draw_rect(b1, Color(0.08, 0.20, 0.32, 0.94), true)
	_canvas.draw_rect(b1, Palette.CYAN, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, b1.position + Vector2(10, 22), "① Vision Encoder", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_math, b1.position + Vector2(10, 42), "6×6 = 36 Patch 特征", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	_canvas.draw_rect(b2, Color(0.32, 0.22, 0.08, 0.94), true)
	_canvas.draw_rect(b2, Palette.GOLD, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_bold, b2.position + Vector2(10, 22), "② Projector 投影桥", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, b2.position + Vector2(10, 42), "输出 %d 视觉 Token" % int(pm["vis_tokens"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)

	_canvas.draw_rect(b3, Color(0.08, 0.26, 0.22, 0.94), true)
	_canvas.draw_rect(b3, Palette.EMERALD, false, 1.6)
	Palette.draw_text(_canvas, Palette.font_bold, b3.position + Vector2(10, 22), "③ 统一 LLM：[视觉词 ; 文本词]", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_math, b3.position + Vector2(10, 42), "跨模态自注意力 → 逐词输出临床报告", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MAIN)

	Palette.draw_glow_arrow(_canvas, b1.position + Vector2(b1.size.x, pipe_h * 0.5), b2.position + Vector2(0, pipe_h * 0.5), Palette.CYAN, 2.0)
	Palette.draw_glow_arrow(_canvas, b2.position + Vector2(b2.size.x, pipe_h * 0.5), b3.position + Vector2(0, pipe_h * 0.5), Palette.GOLD, 2.0)

	# --- Bottom Main Stage: Left Medical Scan + Right Clickable Report Grounding ---
	var stage_y := 86.0
	var split_x := sz.x * 0.48
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, stage_y + 12.0), "医学胸片与实时跨模态注视热力图", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var img_sz := minf(split_x - pad * 2.0 - 10.0, sz.y - stage_y - 44.0)
	var gx := pad + (split_x - pad * 2.0 - img_sz) * 0.5
	var gy := stage_y + 24.0
	var g := 6
	var cell := img_sz / float(g)
	var focus_screen := Vector2(gx + focus.x * img_sz, gy + focus.y * img_sz)

	for r in range(g):
		for c in range(g):
			var u := (float(c) + 0.5) / float(g)
			var v := (float(r) + 0.5) / float(g)
			var cr := Rect2(gx + float(c) * cell + 1.0, gy + float(r) * cell + 1.0, cell - 2.0, cell - 2.0)
			# Procedural chest anatomy background
			var base_v := 0.24
			if pow((u - 0.34) / 0.16, 2.0) + pow((v - 0.46) / 0.26, 2.0) < 1.0 or pow((u - 0.66) / 0.16, 2.0) + pow((v - 0.46) / 0.26, 2.0) < 1.0:
				base_v = 0.11
			if pow((u - 0.50) / 0.13, 2.0) + pow((v - 0.62) / 0.16, 2.0) < 1.0:
				base_v = 0.46 # heart
			if pow((u - 0.68) / 0.10, 2.0) + pow((v - 0.36) / 0.10, 2.0) < 1.1:
				base_v = 0.85 # nodule
			var bg := Color(base_v * 0.65, base_v * 0.78, minf(1.0, base_v * 0.95), 1.0)
			var dist := Vector2(u, v).distance_to(focus)
			var attn := exp(-pow(dist / maxf(rad, 0.08), 2.0))
			var col := bg.lerp(rcol, clampf(attn * 0.82, 0.0, 0.88))
			_canvas.draw_rect(cr, col, true)
			if attn > 0.45:
				_canvas.draw_rect(cr, Palette.GOLD, false, 1.5)
	_canvas.draw_rect(Rect2(gx, gy, img_sz, img_sz), Palette.PANEL_BORDER, false, 1.6)
	# Subtle anatomical landmarks
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(gx + img_sz * 0.56, gy + img_sz * 0.24), "右肺结节", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CORAL)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(gx + img_sz * 0.40, gy + img_sz * 0.65), "心影", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	# --- Right Side: Generated Clinical Report Tokens + Visual Token Bar ---
	var rx := split_x + 12.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, stage_y + 12.0), "点击任意生成的临床报告词，反向溯源注视区域：", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	var rep_box := Rect2(rx, stage_y + 24.0, rw, sz.y - stage_y - 44.0)
	_canvas.draw_rect(rep_box, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(rep_box, Palette.PANEL_BORDER, false, 1.4)

	# Visual tokens strip inside LLM context
	Palette.draw_text(_canvas, Palette.font_ui, rep_box.position + Vector2(12, 22), "LLM 序列前半段：已注入 %d 个视觉 Token" % int(pm["vis_tokens"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	var n_vis_draw := mini(int(pm["vis_tokens"]), 18)
	var vbw := (rw - 24.0 - float(n_vis_draw - 1) * 3.0) / float(n_vis_draw)
	for i in range(n_vis_draw):
		var vr := Rect2(rep_box.position.x + 12.0 + float(i) * (vbw + 3.0), rep_box.position.y + 30.0, vbw, 16.0)
		_canvas.draw_rect(vr, Palette.CYAN if _proj_idx == 0 else Palette.GOLD, true)

	# Clickable report tokens in 2 rows of 3
	Palette.draw_text(_canvas, Palette.font_ui, rep_box.position + Vector2(12, 68), "LLM 序列后半段：自回归生成的放射科诊断报告（可点击）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	_tok_rects.clear()
	var tw := (rw - 36.0) / 3.0
	var active_tok_left := Vector2.ZERO
	for i in range(REPORT_TOKENS.size()):
		var item: Dictionary = REPORT_TOKENS[i]
		var col_i := i % 3
		var row_i := i / 3
		var tr := Rect2(rep_box.position.x + 12.0 + float(col_i) * (tw + 6.0), rep_box.position.y + 80.0 + float(row_i) * 44.0, tw, 36.0)
		_tok_rects.append(tr)
		var is_cur := (i == _active_tok)
		var tc: Color = item["col"]
		_canvas.draw_rect(tr, Color(tc.r * 0.28, tc.g * 0.28, tc.b * 0.28, 0.96) if is_cur else Color(0.09, 0.13, 0.22, 0.90), true)
		_canvas.draw_rect(tr, tc if is_cur else Palette.PANEL_BORDER, false, 2.0 if is_cur else 1.1)
		Palette.draw_text(_canvas, Palette.font_bold, tr.position + Vector2(10, 23), str(item["tok"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if is_cur else Palette.TEXT_MAIN)
		if is_cur:
			active_tok_left = Vector2(tr.position.x, tr.position.y + tr.size.y * 0.5)

	# Draw glowing cross-modal grounding ray from selected report token back to image focus!
	Palette.draw_glow_line(_canvas, active_tok_left, focus_screen, rcol, 2.4)
	var pkt := active_tok_left.lerp(focus_screen, fmod(_pulse * 0.6, 1.0))
	Palette.draw_glow_dot(_canvas, pkt, 4.8, rcol)
	_canvas.draw_arc(focus_screen, 10.0 + 3.0 * sin(_pulse * 2.0), 0.0, TAU, 24, Palette.GOLD, 1.8, true)

	# Grounding note at bottom of right box
	Palette.draw_text(_canvas, Palette.font_bold, rep_box.position + Vector2(12, rep_box.size.y - 34), "跨模态归因：%s" % rt["note"], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, rcol)
	Palette.draw_text(_canvas, Palette.font_ui, rep_box.position + Vector2(12, rep_box.size.y - 14), str(pm["desc"]), HORIZONTAL_ALIGNMENT_LEFT, int(rw - 24.0), 10, Palette.TEXT_MUTED)
