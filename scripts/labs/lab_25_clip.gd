extends LabBase
## Lab 5.3: CLIP / BiomedCLIP Image-Text Contrastive Alignment & Zero-Shot Diagnosis
## Mode 0: Symmetric N x N InfoNCE contrastive matrix & shared multimodal vector alignment
## Mode 1: Zero-Shot medical classification via natural-language clinical prompts

enum Mode { CONTRASTIVE, ZERO_SHOT }

const PAIRS: Array = [
	{"img": "I1 正常胸片", "txt": "T1 双肺清晰无异常",   "col": Palette.EMERALD, "angle": 0.45},
	{"img": "I2 磨玻璃结节","txt": "T2 右肺上叶结节影",   "col": Palette.CORAL,   "angle": 2.02},
	{"img": "I3 左侧气胸", "txt": "T3 左肺压缩气胸线",   "col": Palette.CYAN,    "angle": 3.58},
	{"img": "I4 胸腔积液", "txt": "T4 肋膈角变钝积液",   "col": Palette.GOLD,    "angle": 5.15},
]

var _mode: int = Mode.CONTRASTIVE
var _epoch: int = 80       # 0 .. 100
var _tau: float = 0.12     # temperature
var _zs_img: int = 1       # active unseen test image for zero-shot

var _sim_mat: Array = []   # 4x4 cosine similarity
var _clip_loss: float = 0.0
var _zs_probs: PackedFloat64Array = PackedFloat64Array()
var _pulse: float = 0.0

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _con_box: Control
var _ep_slider: HSlider
var _ep_lbl: Label
var _tau_slider: HSlider
var _tau_lbl: Label
var _zs_box: Control
var _zs_opt: OptionButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_25"


func get_lab_title() -> String:
	return "5.3 CLIP / BiomedCLIP 图文对比 · 跨模态对齐与零样本诊断"


func _ready() -> void:
	_build_ui()
	_recompute()
	_update_formula()
	_update_status()


func _recompute() -> void:
	var n := PAIRS.size()
	var prog := clampf(float(_epoch) / 100.0, 0.0, 1.0)
	_sim_mat.clear()
	for i in range(n):
		var row: Array = []
		for j in range(n):
			var init_s := 0.25 * sin(float(i * 5 + j * 3 + 1))
			var target_s := 0.92 if i == j else (-0.18 + 0.08 * cos(float(i - j)))
			row.append(lerpf(init_s, target_s, prog))
		_sim_mat.append(row)

	# Symmetric InfoNCE loss
	var t := maxf(_tau, 0.04)
	var loss_i2t := 0.0
	var loss_t2i := 0.0
	for i in range(n):
		var m_r := -1e9
		var m_c := -1e9
		for j in range(n):
			m_r = maxf(m_r, float(_sim_mat[i][j]) / t)
			m_c = maxf(m_c, float(_sim_mat[j][i]) / t)
		var sr := 0.0
		var sc := 0.0
		for j in range(n):
			sr += exp(float(_sim_mat[i][j]) / t - m_r)
			sc += exp(float(_sim_mat[j][i]) / t - m_c)
		loss_i2t += -(float(_sim_mat[i][i]) / t - m_r - log(maxf(sr, 1e-9)))
		loss_t2i += -(float(_sim_mat[i][i]) / t - m_c - log(maxf(sc, 1e-9)))
	_clip_loss = 0.5 * (loss_i2t + loss_t2i) / float(n)

	# Zero-shot probabilities for _zs_img
	_zs_probs.resize(n)
	var row_z: Array = _sim_mat[_zs_img]
	var mz := -1e9
	for j in range(n):
		mz = maxf(mz, float(row_z[j]) / t)
	var sz_sum := 0.0
	for j in range(n):
		_zs_probs[j] = exp(float(row_z[j]) / t - mz)
		sz_sum += _zs_probs[j]
	for j in range(n):
		_zs_probs[j] /= maxf(sz_sum, 1e-9)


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
		"CLIP 演示模式",
		Palette.CYAN,
		"如何把医学图像和放射报告放进同一个语义空间？",
		"双塔对比学习：把配对的「图-文」拉近，把不配对的推远，让自然语言成为通用分类器！",
		"[b][color=#38BDF8]一、BiomedCLIP / PubMedCLIP 训练法[/color][/b]\n" +
		"医院 PACS 系统天然存有海量「影像 + 放射科报告」配对。双塔编码器把图像和文本投影到同一单位超球面，通过 InfoNCE 损失把矩阵对角线（配对正样本）点亮、非对角线（错配负样本）压暗。\n\n" +
		"[b][color=#34D399]二、零样本分类（Zero-Shot）[/color][/b]\n" +
		"遇到新罕见病时无需重新训练分类头，只需把候选诊断写成文字提示，计算图像向量与哪句文字最接近即可直接诊断！"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① 图文对比矩阵训练", Mode.CONTRASTIVE)
	_mode_opt.add_item("② 零样本医学分类", Mode.ZERO_SHOT)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_con_box.visible = (_mode == Mode.CONTRASTIVE)
		_zs_box.visible = (_mode == Mode.ZERO_SHOT)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# Contrastive training sliders
	_con_box = VBoxContainer.new()
	_con_box.add_theme_constant_override("separation", 6)
	col.add_child(_con_box)

	var eh: Dictionary = Palette.make_param_header(
		"对比训练轮次",
		Palette.EMERALD,
		"对角线正样本拉近",
		"拖动轮次观察 N×N 矩阵对角线变亮，以及右侧图文向量两两旋转重合。",
		"初始阶段图向量与文向量毫无关联；随着对比学习推进，每一对 (I_k, T_k) 在共享空间里精准对齐。"
	)
	_con_box.add_child(eh["row"])
	_ep_lbl = eh["value_label"]
	_ep_lbl.text = "Epoch 80"

	_ep_slider = HSlider.new()
	_ep_slider.min_value = 0.0
	_ep_slider.max_value = 100.0
	_ep_slider.step = 5.0
	_ep_slider.value = float(_epoch)
	_ep_slider.value_changed.connect(func(v: float) -> void:
		_epoch = int(v)
		_ep_lbl.text = "Epoch %d" % _epoch
		_recompute()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_con_box.add_child(_ep_slider)

	var th: Dictionary = Palette.make_param_header(
		"对比温度 τ",
		Palette.GOLD,
		"可学习温度参数 τ",
		"τ 越小越聚焦难负样本（Hard Negatives），拉大对角线与非对角线的区分度。",
		"CLIP 将 log(1/τ) 设为可学习参数，通常稳定在 τ ≈ 0.07 左右。"
	)
	_con_box.add_child(th["row"])
	_tau_lbl = th["value_label"]
	_tau_lbl.text = "0.12"

	_tau_slider = HSlider.new()
	_tau_slider.min_value = 0.05
	_tau_slider.max_value = 0.60
	_tau_slider.step = 0.01
	_tau_slider.value = _tau
	_tau_slider.value_changed.connect(func(v: float) -> void:
		_tau = v
		_tau_lbl.text = "%.2f" % v
		_recompute()
		_update_formula()
		_update_status()
		pulse_symbol("tau", 0.45)
		_canvas.queue_redraw()
	)
	_con_box.add_child(_tau_slider)

	# Zero-shot selector
	_zs_box = VBoxContainer.new()
	_zs_box.add_theme_constant_override("separation", 6)
	_zs_box.visible = false
	col.add_child(_zs_box)

	_zs_box.add_child(Palette.make_section_header(
		"待测临床影像",
		Palette.GOLD,
		"零样本推理流程",
		"输入未知影像，与 4 句自然语言诊断描述算余弦相似度并过 Softmax 输出置信度。",
		"无需微调任何权重，替换文字提示即可扩展至任意新病种！"
	))

	_zs_opt = Palette.make_option_button()
	for i in range(PAIRS.size()):
		_zs_opt.add_item(str(PAIRS[i]["img"]), i)
	_zs_opt.selected = _zs_img
	_zs_opt.item_selected.connect(func(idx: int) -> void:
		_zs_img = idx
		_recompute()
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_zs_box.add_child(_zs_opt)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "单步推进"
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
	_pulse += delta * 2.4
	if _auto_demo:
		_auto_timer += delta
		if _mode == Mode.CONTRASTIVE:
			if _auto_timer >= 0.35:
				_auto_timer = 0.0
				_epoch = (_epoch + 5) % 105
				_ep_slider.set_value_no_signal(float(_epoch))
				_ep_lbl.text = "Epoch %d" % _epoch
				_recompute()
				_update_formula()
				_update_status()
		else:
			if _auto_timer >= 1.45:
				_auto_timer = 0.0
				step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.CONTRASTIVE:
		_epoch = (_epoch + 20) % 105
		_ep_slider.set_value_no_signal(float(_epoch))
		_ep_lbl.text = "Epoch %d" % _epoch
	else:
		_zs_img = (_zs_img + 1) % PAIRS.size()
		_zs_opt.selected = _zs_img
	_recompute()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_epoch = 80
	_ep_slider.set_value_no_signal(80.0)
	_ep_lbl.text = "Epoch 80"
	_tau = 0.12
	_tau_slider.set_value_no_signal(0.12)
	_tau_lbl.text = "0.12"
	_zs_img = 1
	_zs_opt.selected = 1
	_recompute()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.CONTRASTIVE:
		var diag := float(_sim_mat[0][0])
		var off := float(_sim_mat[0][1])
		_status_lbl.text = "对比进度：Epoch %d / 100\n正样本对平均余弦：%.2f  |  负样本：%.2f\n对称 InfoNCE 损失：%.3f" % [
			_epoch, diag, off, _clip_loss
		]
	else:
		var best_p := _zs_probs[_zs_img] * 100.0
		_status_lbl.text = "输入测试影像：%s\n最高匹配文本：%s\n零样本诊断置信度：%.1f%%（0 微调步）" % [
			PAIRS[_zs_img]["img"], PAIRS[_zs_img]["txt"], best_p
		]


func _update_formula() -> void:
	var tokens: Array = [
		{"key": "l", "text": "L_InfoNCE = -log[ exp(sim(v_i, t_i)/", "color": Palette.HEX_CYAN},
		{"key": "tau", "text": "τ", "color": Palette.HEX_GOLD},
		{"key": "den", "text": ") / Σ_j exp(sim(v_i, t_j)/τ) ]", "color": Palette.HEX_EMERALD},
	]
	var sub := "Epoch = %d  |  tau = %.2f  |  L_CLIP = %.3f  |  Zero-Shot Top1 = %.1f%%" % [
		_epoch, _tau, _clip_loss, _zs_probs[_zs_img] * 100.0
	]
	var detail := "[b][color=#38BDF8]对称 InfoNCE 对比损失[/color][/b]\n" + \
		"一个 Batch 内 N 张医学影像与 N 段放射报告构成 N×N 相似度矩阵。沿行（以图找文）和沿列（以文找图）分别做交叉熵，让对角线正样本分数远超其余 N-1 个负样本。"
	emit_formula("CLIP · 对称 InfoNCE 图文对齐", tokens, sub, "", "拉近配对图文嵌入、推远错配样本，解锁跨模态检索与零样本分类。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.CONTRASTIVE:
		_draw_contrastive(sz)
	else:
		_draw_zero_shot(sz)


func _draw_contrastive(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.54

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① N×N 图文相似度矩阵（对角线拉亮，非对角线推暗）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var mat_sz := minf(split_x - pad * 2.0 - 96.0, sz.y - 110.0)
	var mx := pad + 92.0
	var my := 66.0
	var cell := mat_sz / 4.0

	for i in range(4):
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, my + (float(i) + 0.55) * cell), str(PAIRS[i]["img"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, PAIRS[i]["col"])
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(mx + float(i) * cell + 8.0, my - 10.0), "T%d" % (i + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, PAIRS[i]["col"])

	for r in range(4):
		for c in range(4):
			var sv := float(_sim_mat[r][c])
			var norm := clampf((sv + 0.35) / 1.35, 0.0, 1.0)
			var is_diag := (r == c)
			var cr := Rect2(mx + float(c) * cell + 2.0, my + float(r) * cell + 2.0, cell - 4.0, cell - 4.0)
			var col := Color(0.08, 0.11, 0.18, 0.92).lerp(Palette.EMERALD if is_diag else Palette.CORAL, norm * (0.92 if is_diag else 0.55))
			_canvas.draw_rect(cr, col, true)
			_canvas.draw_rect(cr, Palette.GOLD if is_diag else Palette.PANEL_BORDER, false, 2.0 if is_diag else 1.0)
			Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(cell * 0.22, cell * 0.58), "%+.2f" % sv, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad, my + mat_sz + 24.0), "金框对角线 = 真实配对（拉近至 +0.92）  |  其余 = 负样本（推远）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	# Divider
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# Right panel: Shared unit hypersphere alignment
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 共享多模态单位圆（圆=影像 v_i，菱=文本 t_i）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	var cx := rx + rw * 0.50
	var cy := sz.y * 0.52
	var rad := minf(rw * 0.38, sz.y * 0.34)
	_canvas.draw_arc(Vector2(cx, cy), rad, 0.0, TAU, 48, Palette.AXIS_COLOR, 1.4, true)

	var prog := clampf(float(_epoch) / 100.0, 0.0, 1.0)
	for i in range(4):
		var col: Color = PAIRS[i]["col"]
		var target_a: float = float(PAIRS[i]["angle"])
		var img_a := target_a
		var txt_a := lerpf(target_a + 1.35 * (1.0 if i % 2 == 0 else -1.0), target_a + 0.06, prog)
		var vp := Vector2(cx + cos(img_a) * rad, cy + sin(img_a) * rad)
		var tp := Vector2(cx + cos(txt_a) * rad, cy + sin(txt_a) * rad)
		_canvas.draw_line(Vector2(cx, cy), vp, Color(col.r, col.g, col.b, 0.35), 1.4)
		_canvas.draw_line(Vector2(cx, cy), tp, Color(col.r, col.g, col.b, 0.35), 1.4)
		Palette.draw_glow_line(_canvas, vp, tp, col, 1.8)
		Palette.draw_glow_dot(_canvas, vp, 6.5, col)
		# Diamond for text vector
		var d_pts := PackedVector2Array([tp + Vector2(0, -7), tp + Vector2(7, 0), tp + Vector2(0, 7), tp + Vector2(-7, 0)])
		_canvas.draw_colored_polygon(d_pts, Palette.GOLD)
		Palette.draw_text(_canvas, Palette.font_math, vp + Vector2(8, -4), "I%d" % (i + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, col)
		Palette.draw_text(_canvas, Palette.font_math, tp + Vector2(8, 12), "T%d" % (i + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)


func _draw_zero_shot(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.40
	var cur: Dictionary = PAIRS[_zs_img]

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 未知测试医学影像（未做任何监督微调）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var box := Rect2(pad, 46.0, split_x - pad * 2.0, sz.y - 72.0)
	_canvas.draw_rect(box, Color(0.06, 0.09, 0.16, 0.94), true)
	_canvas.draw_rect(box, cur["col"], false, 2.0)

	# Stylized clinical finding emblem inside box
	var ic := box.get_center() - Vector2(0, 22.0)
	var ir := minf(box.size.x, box.size.y) * 0.28
	_canvas.draw_circle(ic, ir, Color(0.09, 0.14, 0.22, 0.95))
	_canvas.draw_arc(ic, ir, 0.0, TAU, 36, cur["col"], 2.0, true)
	if _zs_img == 1:
		Palette.draw_glow_dot(_canvas, ic + Vector2(ir * 0.35, -ir * 0.22), 11.0, Palette.CORAL)
	elif _zs_img == 2:
		_canvas.draw_line(ic + Vector2(-ir * 0.45, -ir * 0.55), ic + Vector2(-ir * 0.30, ir * 0.55), Palette.CYAN, 3.0)
	elif _zs_img == 3:
		_canvas.draw_rect(Rect2(ic.x - ir * 0.6, ic.y + ir * 0.25, ir * 1.2, ir * 0.45), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.55), true)
	else:
		_canvas.draw_arc(ic, ir * 0.55, 0.0, TAU, 24, Palette.EMERALD, 1.8, true)

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(box.position.x + 18, box.position.y + box.size.y - 44), str(cur["img"]), HORIZONTAL_ALIGNMENT_LEFT, -1, 14, cur["col"])
	Palette.draw_text(_canvas, Palette.font_math, Vector2(box.position.x + 18, box.position.y + box.size.y - 22), "v_img = VisionEncoder(x)", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	# Right side: Zero-Shot text prompt bars
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 与 4 句临床诊断提示词实时相似度匹配（Zero-Shot）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)

	var row_h := (sz.y - 84.0) / 4.0
	for i in range(4):
		var item: Dictionary = PAIRS[i]
		var prob := _zs_probs[i]
		var is_hit := (i == _zs_img)
		var ry := 52.0 + float(i) * row_h
		var r := Rect2(rx, ry, rw, row_h - 12.0)
		_canvas.draw_rect(r, Color(0.06, 0.09, 0.16, 0.92), true)
		_canvas.draw_rect(r, Palette.EMERALD if is_hit else Palette.PANEL_BORDER, false, 1.8 if is_hit else 1.2)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(12, 22), "提示词：「这是一张%s的影像」" % item["txt"], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE if is_hit else Palette.TEXT_MUTED)

		var bw := (rw - 104.0) * prob
		var br := Rect2(r.position.x + 12.0, r.position.y + 34.0, maxf(4.0, bw), maxf(16.0, r.size.y - 44.0))
		_canvas.draw_rect(br, Palette.EMERALD if is_hit else Palette.CYAN, true)
		var lbl := "%.1f%%  ★零样本命中" % (prob * 100.0) if is_hit else "%.1f%%" % (prob * 100.0)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(br.position.x + br.size.x + 8.0, br.position.y + 14.0), lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if is_hit else Palette.TEXT_MUTED)
