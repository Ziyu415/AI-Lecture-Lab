extends LabBase
## Lab 5.5: Medical Vision Foundation Applications — MedSAM Promptable Segmentation & WSI Attention-MIL
## Mode 0: MedSAM interactive positive/negative points & box prompts with multi-mask ambiguity resolution
## Mode 1: Computational Pathology WSI Weakly-Supervised Attention MIL (vs Mean Pooling dilution)

enum Mode { MEDSAM, WSI_MIL }

const G_SAM := 16
const G_WSI := 6

const PROMPT_PRESETS: Array = [
	{"name": "① 单正向点（存在器官/病灶歧义）", "pos": [Vector2(0.42, 0.44)], "neg": [], "box": false, "gran": 1},
	{"name": "② 加负向排除点（精准切离血管）",   "pos": [Vector2(0.42, 0.44)], "neg": [Vector2(0.60, 0.46), Vector2(0.28, 0.62)], "box": false, "gran": 0},
	{"name": "③ 边界框 Box Prompt（临床最稳）", "pos": [], "neg": [], "box": true, "gran": 0},
]

var _mode: int = Mode.MEDSAM
var _preset_idx: int = 1
var _granularity: int = 0   # 0=Tumor only, 1=Whole liver+tumor, 2=Tumor+vessel
var _pos_pts: Array = []    # normalized Vector2
var _neg_pts: Array = []
var _use_box: bool = false
var _use_attn_mil: bool = true

var _sam_rect: Rect2 = Rect2()
var _wsi_malignancy: PackedFloat64Array = PackedFloat64Array()
var _wsi_attn: PackedFloat64Array = PackedFloat64Array()
var _slide_prob: float = 0.94
var _pulse: float = 0.0

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _sam_box: Control
var _preset_opt: OptionButton
var _gran_opt: OptionButton
var _mil_box: Control
var _mil_chk: CheckButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_27"


func get_lab_title() -> String:
	return "5.5 MedSAM 提示分割与病理 WSI-MIL · 医学视觉基座落地"


func _ready() -> void:
	_init_wsi()
	_apply_preset(_preset_idx)
	_build_ui()
	_recompute_mil()
	_update_formula()
	_update_status()


func _init_wsi() -> void:
	_wsi_malignancy.resize(G_WSI * G_WSI)
	for r in range(G_WSI):
		for c in range(G_WSI):
			var idx := r * G_WSI + c
			# Only 4 tiles (11% of whole slide) contain malignant adenocarcinoma!
			var is_tumor := (r == 1 and c == 4) or (r == 2 and c == 4) or (r == 2 and c == 3) or (r == 1 and c == 3)
			_wsi_malignancy[idx] = 0.94 if is_tumor else (0.08 + 0.06 * sin(float(r * 7 + c * 5)))


func _recompute_mil() -> void:
	var n := G_WSI * G_WSI
	_wsi_attn.resize(n)
	if not _use_attn_mil:
		var mean_s := 0.0
		for i in range(n):
			_wsi_attn[i] = 1.0 / float(n)
			mean_s += _wsi_malignancy[i] / float(n)
		_slide_prob = clampf(mean_s * 1.4, 0.05, 0.99)
	else:
		# Softmax gated attention focusing tightly on high-malignancy tiles
		var m := -1e9
		var logits := PackedFloat64Array()
		logits.resize(n)
		for i in range(n):
			logits[i] = _wsi_malignancy[i] * 5.2
			m = maxf(m, logits[i])
		var s := 0.0
		for i in range(n):
			_wsi_attn[i] = exp(logits[i] - m)
			s += _wsi_attn[i]
		var agg := 0.0
		for i in range(n):
			_wsi_attn[i] /= maxf(s, 1e-9)
			agg += _wsi_attn[i] * _wsi_malignancy[i]
		_slide_prob = clampf(agg * 1.05, 0.05, 0.99)


func _apply_preset(idx: int) -> void:
	_preset_idx = idx
	var pr: Dictionary = PROMPT_PRESETS[idx]
	_pos_pts = (pr["pos"] as Array).duplicate()
	_neg_pts = (pr["neg"] as Array).duplicate()
	_use_box = bool(pr["box"])
	_granularity = int(pr["gran"])


# Return tissue class at normalized u,v: 0=bg, 1=liver organ, 2=tumor lesion, 3=adjacent vessel
func _sam_tissue(u: float, v: float) -> int:
	var tumor := pow((u - 0.42) / 0.12, 2.0) + pow((v - 0.44) / 0.12, 2.0)
	if tumor < 1.0:
		return 2
	var vessel := pow((u - 0.60) / 0.08, 2.0) + pow((v - 0.46) / 0.14, 2.0)
	if vessel < 1.0:
		return 3
	var liver := pow((u - 0.40) / 0.28, 2.0) + pow((v - 0.50) / 0.24, 2.0)
	if liver < 1.0:
		return 1
	return 0


func _sam_mask_on(u: float, v: float) -> bool:
	var tis := _sam_tissue(u, v)
	if _use_box:
		return tis == 2
	if _granularity == 0:
		return tis == 2
	if _granularity == 1:
		return tis == 1 or tis == 2
	return tis == 2 or tis == 3


func _sam_iou_scores() -> Array:
	# Simulated predicted IoU for [Tumor, Whole Liver, Tumor+Vessel] depending on prompt clarity
	if _use_box:
		return [0.96, 0.42, 0.58]
	if _neg_pts.size() > 0:
		return [0.94, 0.35, 0.40]
	return [0.84, 0.88, 0.72] # single positive point is ambiguous between tumor & whole liver!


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
		"医学视觉基座范式",
		Palette.CYAN,
		"从专用 U-Net 到通用医学基础模型",
		"传统 2.5 节 U-Net 需要「一病一模型」；MedSAM 和 WSI-MIL 代表了通用提示分割与全片弱监督病理的新范式。",
		"[b][color=#34D399]一、MedSAM（提示式通用分割）[/color][/b]\n" +
		"ViT 图像编码器只需对整张 CT 跑一次；医生点一个正/负点或拉一个框，轻量化 Prompt Encoder + Mask Decoder 毫秒级输出精准掩码，一个模型通吃百种器官与病灶！\n\n" +
		"[b][color=#FBBF24]二、病理全片 Attention-MIL[/color][/b]\n" +
		"一张数字病理 WSI 高达十万像素，恶性肿瘤往往只占不到 10% 面积，且医生只标注整片良/恶性。注意力多实例学习自动给癌变 Patch 分配高权重，同时实现精准诊断与癌区定位！"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① MedSAM 交互式提示分割", Mode.MEDSAM)
	_mode_opt.add_item("② 病理 WSI 注意力 MIL", Mode.WSI_MIL)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_sam_box.visible = (_mode == Mode.MEDSAM)
		_mil_box.visible = (_mode == Mode.WSI_MIL)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# MedSAM controls
	_sam_box = VBoxContainer.new()
	_sam_box.add_theme_constant_override("separation", 6)
	col.add_child(_sam_box)

	_sam_box.add_child(Palette.make_section_header(
		"交互提示策略",
		Palette.EMERALD,
		"提示如何消除分割歧义？",
		"单个正向点无法区分「只切病灶」还是「切整个肝脏」；加负向点或框选后立刻唯一锁定目标。",
		"也可直接在左侧 CT 切片上左键添加绿色正向点、右键添加红色负向点！"
	))

	_preset_opt = Palette.make_option_button()
	for i in range(PROMPT_PRESETS.size()):
		_preset_opt.add_item(str(PROMPT_PRESETS[i]["name"]), i)
	_preset_opt.selected = _preset_idx
	_preset_opt.item_selected.connect(func(idx: int) -> void:
		_apply_preset(idx)
		_gran_opt.selected = _granularity
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_sam_box.add_child(_preset_opt)

	_gran_opt = Palette.make_option_button()
	_gran_opt.add_item("粒度 1 · 仅肝内肿瘤病灶", 0)
	_gran_opt.add_item("粒度 2 · 完整肝脏器官", 1)
	_gran_opt.add_item("粒度 3 · 肿瘤与邻近血管", 2)
	_gran_opt.selected = _granularity
	_gran_opt.item_selected.connect(func(idx: int) -> void:
		_granularity = idx
		_update_status()
		_canvas.queue_redraw()
	)
	_sam_box.add_child(_gran_opt)

	# MIL controls
	_mil_box = VBoxContainer.new()
	_mil_box.add_theme_constant_override("separation", 6)
	_mil_box.visible = false
	col.add_child(_mil_box)

	var mil_pair: Dictionary = Palette.make_toggle_with_help(
		"启用 Attention-MIL 池化",
		_use_attn_mil,
		"均值池化漏诊 vs 注意力池化聚焦",
		"关闭后退化为普通均值池化：4 块恶性癌变被 32 块正常组织稀释，导致整片严重漏诊！",
		"[b][color=#FB7185]大海捞针难题[/color][/b]\n在整张病理切片里癌灶面积常不足 5%~10%。Mean Pooling 把所有块一视同仁平均，恶性信号瞬间淹没；Attention-MIL 通过门控注意力 a_k 自动把 85%+ 权重集中在恶性块上！"
	)
	_mil_chk = mil_pair["check"]
	_mil_chk.toggled.connect(func(v: bool) -> void:
		_use_attn_mil = v
		_recompute_mil()
		_update_formula()
		_update_status()
		pulse_symbol("att", 0.55)
		_canvas.queue_redraw()
	)
	_mil_box.add_child(mil_pair["row"])

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "切换对比"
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
		if _auto_timer >= 1.65:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.MEDSAM:
		_preset_idx = (_preset_idx + 1) % PROMPT_PRESETS.size()
		_apply_preset(_preset_idx)
		_preset_opt.selected = _preset_idx
		_gran_opt.selected = _granularity
	else:
		_use_attn_mil = not _use_attn_mil
		_mil_chk.set_pressed_no_signal(_use_attn_mil)
		_recompute_mil()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_apply_preset(1)
	_preset_opt.selected = 1
	_gran_opt.selected = _granularity
	_use_attn_mil = true
	_mil_chk.set_pressed_no_signal(true)
	_recompute_mil()
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.MEDSAM:
		var ious := _sam_iou_scores()
		_status_lbl.text = "当前提示：%s\n病灶预测 IoU：%.2f  |  完整器官 IoU：%.2f\n可在 CT 图上左键点正提示、右键点负排除。" % [
			PROMPT_PRESETS[_preset_idx]["name"], float(ious[0]), float(ious[1])
		]
	else:
		var tumor_w := 0.0
		for i in range(G_WSI * G_WSI):
			if _wsi_malignancy[i] > 0.5:
				tumor_w += _wsi_attn[i]
		_status_lbl.text = "聚合方式：%s\n4 块恶性癌变所获总权重：%.1f%%\n整片 WSI 恶性诊断置信度：%.1f%%" % [
			"Attention-MIL 注意力池化" if _use_attn_mil else "普通 Mean Pooling（严重稀释）",
			tumor_w * 100.0, _slide_prob * 100.0
		]


func _update_formula() -> void:
	if _mode == Mode.MEDSAM:
		var ious := _sam_iou_scores()
		var tokens: Array = [
			{"key": "enc", "text": "M = Dec( ", "color": Palette.HEX_TEXT},
			{"key": "img", "text": "Enc_img(X)", "color": Palette.HEX_CYAN},
			{"key": "prm", "text": ", Enc_prompt(p+, p-, box)", "color": Palette.HEX_EMERALD},
			{"key": "end", "text": " )", "color": Palette.HEX_TEXT},
		]
		var sub := "Prompt = %s  |  IoU_lesion = %.2f  |  IoU_organ = %.2f" % [
			"Box" if _use_box else ("+%d/-%d pts" % [_pos_pts.size(), _neg_pts.size()]),
			float(ious[0]), float(ious[1])
		]
		var detail := "[b][color=#34D399]解耦式图像编码 + 实时提示解码[/color][/b]\n" + \
			"计算最重的 ViT 图像编码 Enc_img(X) 只需运行一次并缓存特征；医生每次点击或画框只运行极轻量的 Prompt 编码与 Mask 解码，实现 50ms 级交互式全器官分割。"
		emit_formula("MedSAM · 交互提示医学分割", tokens, sub, "", "单次图像编码 + 轻量化点/框提示解码，统一百种医学病灶分割。", detail)
	else:
		var tokens: Array = [
			{"key": "att", "text": "a_k = Softmax( w^T · tanh(V·h_k) ),    ", "color": Palette.HEX_GOLD},
			{"key": "bag", "text": "z_slide = Σ_{k=1}^K a_k · h_k", "color": Palette.HEX_EMERALD},
		]
		var sub := "Mode = %s  |  Malignant Tiles = 4/36  |  Slide P(cancer) = %.1f%%" % [
			"Attention-MIL" if _use_attn_mil else "Mean-Pool", _slide_prob * 100.0
		]
		var detail := "[b][color=#FBBF24]Attention-Based MIL（ABMIL）[/color][/b]\n" + \
			"对整张 WSI 切出的 K 个 Patch 特征 h_k 分别打分归一化为注意力权重 a_k，再加权汇聚成整片向量 z_slide 预测切片级诊断标签。无需医生在几万个块上逐块勾画，就能自动生成高精度肿瘤热力图！"
		emit_formula("WSI Attention-MIL · 弱监督全片病理", tokens, sub, "", "仅凭整片级诊断标签，通过注意力池化自动发现并定位稀疏恶性癌区。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed:
		var mb := event as InputEventMouseButton
		if _mode == Mode.MEDSAM and _sam_rect.has_point(mb.position):
			var uv := Vector2((mb.position.x - _sam_rect.position.x) / _sam_rect.size.x, (mb.position.y - _sam_rect.position.y) / _sam_rect.size.y)
			_use_box = false
			if mb.button_index == MOUSE_BUTTON_LEFT:
				_pos_pts.append(uv)
				if _pos_pts.size() > 4:
					_pos_pts.pop_front()
			elif mb.button_index == MOUSE_BUTTON_RIGHT:
				_neg_pts.append(uv)
				if _neg_pts.size() > 4:
					_neg_pts.pop_front()
				_granularity = 0
				_gran_opt.selected = 0
			_update_formula()
			_update_status()
			_canvas.queue_redraw()
			return
		if mb.button_index == MOUSE_BUTTON_LEFT:
			step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.MEDSAM:
		_draw_medsam(sz)
	else:
		_draw_mil(sz)


func _draw_medsam(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.56

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 腹部 CT 切片提示分割（左键绿点=+正向，右键红点=-排除）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var img_sz := minf(split_x - pad * 2.0 - 16.0, sz.y - 78.0)
	var gx := pad + (split_x - pad * 2.0 - img_sz) * 0.5
	var gy := 42.0
	_sam_rect = Rect2(gx, gy, img_sz, img_sz)
	var cell := img_sz / float(G_SAM)

	for r in range(G_SAM):
		for c in range(G_SAM):
			var u := (float(c) + 0.5) / float(G_SAM)
			var v := (float(r) + 0.5) / float(G_SAM)
			var tis := _sam_tissue(u, v)
			var col := Color(0.08, 0.11, 0.17, 1.0)
			if tis == 1:
				col = Color(0.24, 0.30, 0.38, 1.0) # liver
			elif tis == 2:
				col = Color(0.68, 0.34, 0.42, 1.0) # tumor
			elif tis == 3:
				col = Color(0.56, 0.46, 0.24, 1.0) # vessel
			if _sam_mask_on(u, v):
				col = col.lerp(Palette.EMERALD, 0.58)
			var cr := Rect2(gx + float(c) * cell, gy + float(r) * cell, cell + 0.5, cell + 0.5)
			_canvas.draw_rect(cr, col, true)

	_canvas.draw_rect(_sam_rect, Palette.PANEL_BORDER, false, 1.6)

	# Draw Box prompt or point prompts
	if _use_box:
		var br := Rect2(gx + img_sz * 0.27, gy + img_sz * 0.29, img_sz * 0.30, img_sz * 0.30)
		_canvas.draw_rect(br, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.14), true)
		_canvas.draw_rect(br, Palette.GOLD, false, 2.4)
		Palette.draw_text(_canvas, Palette.font_bold, br.position + Vector2(4, -6), "Box Prompt", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	for p_v in _pos_pts:
		var p: Vector2 = p_v
		var sp := Vector2(gx + p.x * img_sz, gy + p.y * img_sz)
		Palette.draw_glow_dot(_canvas, sp, 7.0, Palette.EMERALD)
		Palette.draw_text(_canvas, Palette.font_bold, sp + Vector2(-4, 4), "+", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.BLACK)

	for p_v in _neg_pts:
		var p: Vector2 = p_v
		var sp := Vector2(gx + p.x * img_sz, gy + p.y * img_sz)
		Palette.draw_glow_dot(_canvas, sp, 7.0, Palette.CORAL)
		Palette.draw_text(_canvas, Palette.font_bold, sp + Vector2(-3, 4), "-", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(gx, gy + img_sz + 18.0), "灰蓝=肝脏   红=肝内肿瘤   金=邻近血管   亮绿=MedSAM 预测掩码", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	# Right panel: Multi-Mask Ambiguity Output & Predicted IoU
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② Mask Decoder 多粒度候选与 IoU 评分", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	var ious := _sam_iou_scores()
	var names := ["掩码 1 · 仅肝内肿瘤（局部）", "掩码 2 · 完整肝脏器官（整体）", "掩码 3 · 肿瘤含邻近血管"]
	var cols := [Palette.EMERALD, Palette.CYAN, Palette.GOLD]
	var card_h := (sz.y - 94.0) / 3.0
	for i in range(3):
		var cy := 44.0 + float(i) * card_h
		var r := Rect2(rx, cy, rw, card_h - 12.0)
		var is_sel := (i == _granularity)
		_canvas.draw_rect(r, Color(0.08, 0.14, 0.22, 0.94) if is_sel else Color(0.06, 0.09, 0.16, 0.88), true)
		_canvas.draw_rect(r, cols[i] if is_sel else Palette.PANEL_BORDER, false, 2.0 if is_sel else 1.2)
		Palette.draw_text(_canvas, Palette.font_bold, r.position + Vector2(12, 22), names[i], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, cols[i] if is_sel else Palette.TEXT_MAIN)
		var iv: float = float(ious[i])
		var bw := (rw - 24.0) * iv
		_canvas.draw_rect(Rect2(r.position.x + 12, r.position.y + 34, rw - 24.0, 18.0), Color(0.11, 0.14, 0.22, 0.9), true)
		_canvas.draw_rect(Rect2(r.position.x + 12, r.position.y + 34, bw, 18.0), cols[i], true)
		Palette.draw_text(_canvas, Palette.font_math, r.position + Vector2(16, 48), "Predicted IoU = %.2f" % iv, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(rx, sz.y - 16.0), "MedSAM 一次同时吐出 3 个粒度掩码，用负向点或框选消除歧义。", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)


func _draw_mil(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.56

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 数字病理全片 WSI（仅 4/36 块为恶性腺癌，无图块级标注）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var grid_sz := minf(split_x - pad * 2.0 - 16.0, sz.y - 78.0)
	var gx := pad + (split_x - pad * 2.0 - grid_sz) * 0.5
	var gy := 42.0
	var cell := grid_sz / float(G_WSI)

	var max_a := 0.001
	for i in range(G_WSI * G_WSI):
		max_a = maxf(max_a, _wsi_attn[i])

	for r in range(G_WSI):
		for c in range(G_WSI):
			var idx := r * G_WSI + c
			var is_mal := _wsi_malignancy[idx] > 0.5
			var a_norm := _wsi_attn[idx] / max_a
			var cr := Rect2(gx + float(c) * cell + 2.0, gy + float(r) * cell + 2.0, cell - 4.0, cell - 4.0)
			var base := Color(0.28, 0.16, 0.34, 0.90) if is_mal else Color(0.14, 0.16, 0.24, 0.88)
			var heat := Palette.CORAL if _use_attn_mil else Palette.CYAN
			var col := base.lerp(heat, clampf(a_norm * (0.85 if _use_attn_mil else 0.25), 0.0, 0.90))
			_canvas.draw_rect(cr, col, true)
			_canvas.draw_rect(cr, Palette.GOLD if (is_mal and _use_attn_mil) else Palette.PANEL_BORDER, false, 2.0 if (is_mal and _use_attn_mil) else 1.0)
			Palette.draw_text(_canvas, Palette.font_math, cr.position + Vector2(4, cell * 0.56), "%.0f%%" % (_wsi_attn[idx] * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE if a_norm > 0.5 else Palette.TEXT_MUTED)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(gx, gy + grid_sz + 18.0), "格内数字 = 池化权重 a_k；金框 = 注意力自动定位出的稀疏癌变区", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	# Right panel: Bag Aggregation & Slide Diagnosis
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 整片级诊断汇聚（Bag Prediction）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if _use_attn_mil else Palette.CORAL)

	var box := Rect2(rx, 44.0, rw, sz.y - 72.0)
	_canvas.draw_rect(box, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(box, Palette.EMERALD if _use_attn_mil else Palette.CORAL, false, 1.6)

	var mode_name := "Attention-MIL（门控注意力加权）" if _use_attn_mil else "Mean Pooling（36 块等权平均）"
	Palette.draw_text(_canvas, Palette.font_bold, box.position + Vector2(12, 28), mode_name, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if _use_attn_mil else Palette.CORAL)

	var tumor_w := 0.0
	for i in range(G_WSI * G_WSI):
		if _wsi_malignancy[i] > 0.5:
			tumor_w += _wsi_attn[i]

	var bw := rw - 24.0
	Palette.draw_text(_canvas, Palette.font_ui, box.position + Vector2(12, 66), "癌变区域所占注意力总权重：%.1f%%" % (tumor_w * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	_canvas.draw_rect(Rect2(box.position.x + 12, box.position.y + 74, bw, 18.0), Color(0.11, 0.14, 0.22, 0.9), true)
	_canvas.draw_rect(Rect2(box.position.x + 12, box.position.y + 74, bw * tumor_w, 18.0), Palette.GOLD, true)

	Palette.draw_text(_canvas, Palette.font_ui, box.position + Vector2(12, 120), "整片恶性腺癌预测概率：%.1f%%" % (_slide_prob * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if _slide_prob > 0.7 else Palette.CORAL)
	_canvas.draw_rect(Rect2(box.position.x + 12, box.position.y + 128, bw, 22.0), Color(0.11, 0.14, 0.22, 0.9), true)
	_canvas.draw_rect(Rect2(box.position.x + 12, box.position.y + 128, bw * _slide_prob, 22.0), Palette.EMERALD if _slide_prob > 0.7 else Palette.CORAL, true)

	var verdict := "✓ 检出恶性腺癌 + 自动输出热力图" if _slide_prob > 0.7 else "✕ 严重漏诊！4 块癌灶被 32 块正常组织稀释"
	Palette.draw_text(_canvas, Palette.font_bold, box.position + Vector2(12, 184), verdict, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD if _slide_prob > 0.7 else Palette.CORAL)
