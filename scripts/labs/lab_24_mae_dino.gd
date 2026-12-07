extends LabBase
## Lab 5.2: Vision Self-Supervised Pretraining — MAE (75% Masking) & DINOv2 Self-Distillation
## Mode 0: Masked Autoencoder (MAE) masking ratio trade-off (15% cheating vs 75% sweet spot vs 92% collapse)
## Mode 1: DINOv2 Student-Teacher EMA self-distillation emerging zero-label lesion segmentation attention

enum Mode { MAE, DINO }

const G := 8 # 8x8 visual patches

var _mode: int = Mode.MAE
var _mask_ratio: float = 0.75
var _dino_epoch: int = 75   # 0 .. 100
var _mask_order: Array = [] # deterministic pseudo-random permutation of 0..63
var _pulse: float = 0.0

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _mae_box: Control
var _mask_slider: HSlider
var _mask_lbl: Label
var _dino_box: Control
var _epoch_slider: HSlider
var _epoch_lbl: Label
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_24"


func get_lab_title() -> String:
	return "5.2 视觉自监督：MAE 与 DINOv2 · 无标注预训练医学基座"


func _ready() -> void:
	_init_mask_order()
	_build_ui()
	_update_formula()
	_update_status()


func _init_mask_order() -> void:
	# Deterministic well-mixed permutation of 64 patches
	_mask_order.clear()
	var rng := RandomNumberGenerator.new()
	rng.seed = 202605
	for i in range(G * G):
		_mask_order.append(i)
	for i in range(G * G - 1, 0, -1):
		var j := rng.randi_range(0, i)
		var tmp = _mask_order[i]
		_mask_order[i] = _mask_order[j]
		_mask_order[j] = tmp


func _is_masked(idx: int) -> bool:
	var n_mask := int(round(_mask_ratio * float(G * G)))
	for k in range(n_mask):
		if int(_mask_order[k]) == idx:
			return true
	return false


func _mae_probe_acc(m: float) -> float:
	# Inverted-U peaking sharply around 75% masking (famous He et al. MAE finding)
	var peak := 0.89
	var dist := (m - 0.75) / 0.34
	var base := peak - 0.30 * dist * dist
	if m > 0.86:
		base -= (m - 0.86) * 2.2
	return clampf(base, 0.45, 0.90)


func _patch_anatomy_val(r: int, c: int) -> float:
	var u := (float(c) + 0.5) / float(G)
	var v := (float(r) + 0.5) / float(G)
	var dx := u - 0.5
	var dy := v - 0.5
	if dx * dx + dy * dy > 0.22:
		return 0.08
	# Lung cavities
	var ll := pow((u - 0.34) / 0.14, 2.0) + pow((v - 0.48) / 0.22, 2.0)
	var rl := pow((u - 0.66) / 0.14, 2.0) + pow((v - 0.48) / 0.22, 2.0)
	var val := 0.35
	if ll < 1.0 or rl < 1.0:
		val = 0.14
	# Right lung bright tumor lesion
	var nod := pow((u - 0.66) / 0.11, 2.0) + pow((v - 0.40) / 0.11, 2.0)
	if nod < 1.1:
		val = 0.92
	return val


func _dino_attn_weight(r: int, c: int, epoch: int) -> float:
	var u := (float(c) + 0.5) / float(G)
	var v := (float(r) + 0.5) / float(G)
	var prog := clampf(float(epoch) / 100.0, 0.0, 1.0)
	var lesion := exp(-(pow((u - 0.66) / 0.14, 2.0) + pow((v - 0.40) / 0.14, 2.0)))
	var noise := 0.5 + 0.4 * sin(float(r * 13 + c * 7))
	return clampf(lerpf(noise * 0.45, lesion, prog * prog), 0.02, 1.0)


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
		"自监督预训练路线",
		Palette.CYAN,
		"海量无标注医学影像如何自学成才？",
		"医院有数百万张无标注 CT 与病理切片，MAE 和 DINOv2 是当今医学视觉基座（UNI / RETFound）的核心引擎。",
		"[b][color=#38BDF8]一、MAE（掩码自编码器，如 RETFound / MedMAE）[/color][/b]\n" +
		"随机遮掉 [color=#FBBF24]75%[/color] 的图像块，只把剩下的 25% 喂给大编码器（省 4 倍算力！），再让小解码器补全整图，强迫模型真正学懂器官解剖结构。\n\n" +
		"[b][color=#34D399]二、DINOv2（师生自蒸馏，如病理 UNI / Virchow）[/color][/b]\n" +
		"让看局部裁剪的 Student 去对齐看全局大图的 EMA Teacher 特征分布，全程零人工标注，却神奇地涌现出精准病灶分割注意力！"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① MAE 高比例掩码重建", Mode.MAE)
	_mode_opt.add_item("② DINOv2 师生自蒸馏", Mode.DINO)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_mae_box.visible = (_mode == Mode.MAE)
		_dino_box.visible = (_mode == Mode.DINO)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# MAE controls
	_mae_box = VBoxContainer.new()
	_mae_box.add_theme_constant_override("separation", 6)
	col.add_child(_mae_box)

	var mh: Dictionary = Palette.make_param_header(
		"图像掩码比例 m",
		Palette.GOLD,
		"为什么图像掩码需要 75% 而不是 15%？",
		"图像像素空间冗余极高：仅遮 15% 时模型靠邻居像素插值就能作弊；遮掉 75% 才被迫学懂整体解剖学！",
		"把滑块从 15% 拖到 75% 再拖到 95%，观察右侧表征质量曲线如何呈现经典的倒 U 型峰顶。"
	)
	_mae_box.add_child(mh["row"])
	_mask_lbl = mh["value_label"]
	_mask_lbl.text = "75%"

	_mask_slider = HSlider.new()
	_mask_slider.min_value = 0.15
	_mask_slider.max_value = 0.95
	_mask_slider.step = 0.05
	_mask_slider.value = _mask_ratio
	_mask_slider.value_changed.connect(func(v: float) -> void:
		_mask_ratio = v
		_mask_lbl.text = "%d%%" % int(round(v * 100.0))
		_update_formula()
		_update_status()
		pulse_symbol("m", 0.5)
		_canvas.queue_redraw()
	)
	_mae_box.add_child(_mask_slider)

	# DINO controls
	_dino_box = VBoxContainer.new()
	_dino_box.add_theme_constant_override("separation", 6)
	_dino_box.visible = false
	col.add_child(_dino_box)

	var eh: Dictionary = Palette.make_param_header(
		"无监督蒸馏轮次",
		Palette.EMERALD,
		"零标注涌现病灶分割",
		"随自蒸馏轮次推进，观察 ViT [CLS] 注意力如何从杂乱噪声自动聚焦到肺部结节。",
		"Teacher 参数通过动量滑动平均 θ_t ← λθ_t + (1-λ)θ_s 缓慢更新，并结合 Centering 防止师生一起输出常数塌缩。"
	)
	_dino_box.add_child(eh["row"])
	_epoch_lbl = eh["value_label"]
	_epoch_lbl.text = "Epoch 75"

	_epoch_slider = HSlider.new()
	_epoch_slider.min_value = 0.0
	_epoch_slider.max_value = 100.0
	_epoch_slider.step = 5.0
	_epoch_slider.value = float(_dino_epoch)
	_epoch_slider.value_changed.connect(func(v: float) -> void:
		_dino_epoch = int(v)
		_epoch_lbl.text = "Epoch %d" % _dino_epoch
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_dino_box.add_child(_epoch_slider)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "演进一步"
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
		if _mode == Mode.MAE:
			if _auto_timer >= 1.25:
				_auto_timer = 0.0
				step_forward()
		else:
			if _auto_timer >= 0.35:
				_auto_timer = 0.0
				_dino_epoch = (_dino_epoch + 5) % 105
				_epoch_slider.set_value_no_signal(float(_dino_epoch))
				_epoch_lbl.text = "Epoch %d" % _dino_epoch
				_update_formula()
				_update_status()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.MAE:
		var stops := [0.15, 0.45, 0.75, 0.90]
		var next_v := 0.15
		for s: float in stops:
			if s > _mask_ratio + 0.02:
				next_v = s
				break
		_mask_ratio = next_v
		_mask_slider.set_value_no_signal(_mask_ratio)
		_mask_lbl.text = "%d%%" % int(round(_mask_ratio * 100.0))
	else:
		_dino_epoch = (_dino_epoch + 20) % 105
		_epoch_slider.set_value_no_signal(float(_dino_epoch))
		_epoch_lbl.text = "Epoch %d" % _dino_epoch
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_mask_ratio = 0.75
	_mask_slider.set_value_no_signal(0.75)
	_mask_lbl.text = "75%"
	_dino_epoch = 75
	_epoch_slider.set_value_no_signal(75.0)
	_epoch_lbl.text = "Epoch 75"
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.MAE:
		var vis_pct := int(round((1.0 - _mask_ratio) * 100.0))
		var speed := 1.0 / maxf(1.0 - _mask_ratio, 0.05)
		var acc := _mae_probe_acc(_mask_ratio) * 100.0
		var note := "黄金甜点：强迫学懂解剖结构且编码加速 4×！"
		if _mask_ratio < 0.40:
			note = "遮盖过少：相邻插值即可作弊，学不到深层语义。"
		elif _mask_ratio > 0.85:
			note = "遮盖过度：残留线索过少，重建开始崩溃。"
		_status_lbl.text = "掩码率：%d%%  |  编码器仅看：%d%% 块\n预训练编码器提速：%.1f×\n下游医学分类线性评估：%.1f%%\n%s" % [
			int(round(_mask_ratio * 100.0)), vis_pct, speed, acc, note
		]
	else:
		var iou := clampf(0.18 + 0.68 * pow(float(_dino_epoch) / 100.0, 1.4), 0.18, 0.86)
		_status_lbl.text = "自蒸馏进度：Epoch %d / 100\n使用人工分割标注数：0 张\n[CLS] 注意力自动锁定病灶 IoU：%.2f" % [
			_dino_epoch, iou
		]


func _update_formula() -> void:
	if _mode == Mode.MAE:
		var tokens: Array = [
			{"key": "l", "text": "L_MAE = (1 / |M|) · Σ_{i∈M} ||x_i - x_hat_i||^2,   ", "color": Palette.HEX_CYAN},
			{"key": "m", "text": "m = %.2f" % _mask_ratio, "color": Palette.HEX_GOLD},
		]
		var sub := "Masked = %d%%  |  Visible to Encoder = %d%%  |  Linear Probe = %.1f%%" % [
			int(round(_mask_ratio * 100.0)), int(round((1.0 - _mask_ratio) * 100.0)), _mae_probe_acc(_mask_ratio) * 100.0
		]
		var detail := "[b][color=#FBBF24]MAE 非对称编解码设计[/color][/b]\n" + \
			"损失只算在被遮盖集合 M 的图块上；且庞大的 ViT 编码器完全跳过 [MASK] 块，仅对 25% 可见块做自注意力，训练速度比传统方法快 3~4 倍。"
		emit_formula("MAE · 高比例掩码像素重建", tokens, sub, "", "遮盖 75% 视觉块迫使模型理解整体解剖语义，而非局部像素插值。", detail)
	else:
		var tokens: Array = [
			{"key": "h", "text": "L_DINO = -Σ P_teacher(x_g) · log P_student(x_l),   ", "color": Palette.HEX_EMERALD},
			{"key": "ema", "text": "θ_t ← λ·θ_t + (1-λ)·θ_s", "color": Palette.HEX_GOLD},
		]
		var sub := "Epoch = %d / 100  |  Labels = 0  |  EMA lambda = 0.996" % _dino_epoch
		var detail := "[b][color=#34D399]DINOv2 为何能统治计算病理基础模型（UNI / Virchow）？[/color][/b]\n" + \
			"让只看到局部小窗 x_l 的学生网络预测看到全局视野 x_g 的老师网络输出，迫使网络学会「局部到整体」的强语义不变性，无需任何像素标注就能自发涌现出病灶边界分割。"
		emit_formula("DINOv2 · 师生自蒸馏（无标签）", tokens, sub, "", "利用全局-局部裁剪自蒸馏与 EMA 教师，零标注涌现病灶语义表征。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.MAE:
		_draw_mae(sz)
	else:
		_draw_dino(sz)


func _draw_mae(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.62

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① MAE 非对称编解码（左：掩码输入仅 25% 进编码器   右：解码重建解剖图）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var g_sz := minf((split_x - pad * 3.0 - 44.0) * 0.5, sz.y - 110.0)
	var gy := 52.0
	var left_x := pad + 6.0
	var right_x := left_x + g_sz + 48.0
	var cell := g_sz / float(G)

	# Draw Left: Masked input
	for r in range(G):
		for c in range(G):
			var idx := r * G + c
			var cr := Rect2(left_x + float(c) * cell + 1.0, gy + float(r) * cell + 1.0, cell - 2.0, cell - 2.0)
			if _is_masked(idx):
				_canvas.draw_rect(cr, Color(0.08, 0.10, 0.16, 0.95), true)
				_canvas.draw_rect(cr, Color(0.24, 0.28, 0.38, 0.5), false, 1.0)
			else:
				var v := _patch_anatomy_val(r, c)
				var col := Color(0.95, 0.45, 0.52, 1.0) if v > 0.7 else Color(v * 0.75, v * 0.92, minf(1.0, v * 1.15), 1.0)
				_canvas.draw_rect(cr, col, true)
				_canvas.draw_rect(cr, Palette.CYAN, false, 1.2)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(left_x, gy + g_sz + 20.0), "掩码输入（遮去 %d%%）" % int(round(_mask_ratio * 100.0)), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)

	# Arrow Encoder -> Decoder
	var a0 := Vector2(left_x + g_sz + 6.0, gy + g_sz * 0.5)
	var a1 := Vector2(right_x - 6.0, gy + g_sz * 0.5)
	Palette.draw_glow_arrow(_canvas, a0, a1, Palette.EMERALD, 2.4)
	Palette.draw_text(_canvas, Palette.font_math, a0.lerp(a1, 0.5) + Vector2(-18, -12), "ViT", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Draw Right: Reconstructed CT slice (blurs if mask > 0.86)
	var blur_err := maxf(0.0, (_mask_ratio - 0.80) * 3.8)
	for r in range(G):
		for c in range(G):
			var idx := r * G + c
			var cr := Rect2(right_x + float(c) * cell + 1.0, gy + float(r) * cell + 1.0, cell - 2.0, cell - 2.0)
			var v := _patch_anatomy_val(r, c)
			if _is_masked(idx):
				v = lerpf(v, 0.28, clampf(blur_err, 0.08, 0.85))
			var col := Color(0.92, 0.45, 0.52, 0.95) if v > 0.65 else Color(v * 0.75, v * 0.92, minf(1.0, v * 1.12), 0.95)
			_canvas.draw_rect(cr, col, true)
			if _is_masked(idx):
				_canvas.draw_rect(cr, Palette.EMERALD if blur_err < 0.3 else Palette.CORAL, false, 1.0)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(right_x, gy + g_sz + 20.0), "解码重建图（绿框=模型推理补全）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)

	# Divider
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# Right panel: Masking Ratio vs Representation Quality (Inverted-U curve)
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 掩码率 vs 学到的语义质量", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	var cr := Rect2(rx, 42.0, rw, sz.y - 68.0)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var plot := Rect2(cr.position.x + 34.0, cr.position.y + 24.0, cr.size.x - 48.0, cr.size.y - 60.0)
	var pts := PackedVector2Array()
	for s in range(33):
		var mv := 0.15 + 0.80 * float(s) / 32.0
		var acc := _mae_probe_acc(mv)
		var px := plot.position.x + (mv - 0.15) / 0.80 * plot.size.x
		var py := plot.position.y + (1.0 - (acc - 0.45) / 0.50) * plot.size.y
		pts.append(Vector2(px, py))
	Palette.draw_glow_polyline(_canvas, pts, Palette.EMERALD, 2.5, 0.25)

	# 75% sweet-spot marker
	var x75 := plot.position.x + (0.75 - 0.15) / 0.80 * plot.size.x
	_canvas.draw_line(Vector2(x75, plot.position.y), Vector2(x75, plot.position.y + plot.size.y), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.5), 1.4, true)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(x75 - 26, plot.position.y + 14), "75%最优", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	var cur_px := plot.position.x + (_mask_ratio - 0.15) / 0.80 * plot.size.x
	var cur_acc := _mae_probe_acc(_mask_ratio)
	var cur_py := plot.position.y + (1.0 - (cur_acc - 0.45) / 0.50) * plot.size.y
	Palette.draw_glow_dot(_canvas, Vector2(cur_px, cur_py), 7.0, Palette.GOLD)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(cur_px - 20, cur_py - 14), "%.1f%%" % (cur_acc * 100.0), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_math, Vector2(plot.position.x, plot.position.y + plot.size.y + 16), "15% (作弊)             75%             95%", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)


func _draw_dino(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.54

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① DINOv2 师生自蒸馏架构（零标注，局部对齐全局）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var lx := pad + 10.0
	var lw := split_x - pad * 2.0 - 10.0

	# Teacher branch (top)
	var t_in := Rect2(lx, 56.0, 105.0, 56.0)
	var t_net := Rect2(lx + 135.0, 56.0, 145.0, 56.0)
	_canvas.draw_rect(t_in, Color(0.08, 0.24, 0.22, 0.94), true)
	_canvas.draw_rect(t_in, Palette.EMERALD, false, 1.6)
	Palette.draw_text(_canvas, Palette.font_bold, t_in.position + Vector2(10, 24), "全局大图 x_g", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	Palette.draw_text(_canvas, Palette.font_ui, t_in.position + Vector2(10, 42), "完整器官视野", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	_canvas.draw_rect(t_net, Color(0.10, 0.28, 0.24, 0.94), true)
	_canvas.draw_rect(t_net, Palette.EMERALD, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_bold, t_net.position + Vector2(10, 24), "EMA Teacher ViT", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_ui, t_net.position + Vector2(10, 42), "Stop-Grad + 居中防塌缩", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.EMERALD)
	Palette.draw_glow_arrow(_canvas, t_in.position + Vector2(105, 28), t_net.position + Vector2(0, 28), Palette.EMERALD, 2.0)

	# Student branch (bottom)
	var s_in := Rect2(lx, 178.0, 105.0, 56.0)
	var s_net := Rect2(lx + 135.0, 178.0, 145.0, 56.0)
	_canvas.draw_rect(s_in, Color(0.10, 0.20, 0.34, 0.94), true)
	_canvas.draw_rect(s_in, Palette.CYAN, false, 1.6)
	Palette.draw_text(_canvas, Palette.font_bold, s_in.position + Vector2(10, 24), "局部裁剪 x_l", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CYAN)
	Palette.draw_text(_canvas, Palette.font_ui, s_in.position + Vector2(10, 42), "只见一角病灶", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.TEXT_MUTED)

	_canvas.draw_rect(s_net, Color(0.10, 0.24, 0.38, 0.94), true)
	_canvas.draw_rect(s_net, Palette.CYAN, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_bold, s_net.position + Vector2(10, 24), "Student ViT", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Color.WHITE)
	Palette.draw_text(_canvas, Palette.font_ui, s_net.position + Vector2(10, 42), "梯度反向更新 θ_s", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.CYAN)
	Palette.draw_glow_arrow(_canvas, s_in.position + Vector2(105, 28), s_net.position + Vector2(0, 28), Palette.CYAN, 2.0)

	# EMA dashed arrow from Student up to Teacher
	var ema_s := s_net.position + Vector2(72, 0)
	var ema_t := t_net.position + Vector2(72, 56)
	Palette.draw_glow_arrow(_canvas, ema_s, ema_t, Palette.GOLD, 1.8)
	Palette.draw_text(_canvas, Palette.font_math, ema_s.lerp(ema_t, 0.5) + Vector2(8, 4), "EMA 滑动平均", HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Palette.GOLD)

	# Cross-Entropy Alignment Box at bottom left
	var ce_r := Rect2(lx, 264.0, minf(lw, 290.0), 56.0)
	_canvas.draw_rect(ce_r, Color(0.16, 0.12, 0.26, 0.92), true)
	_canvas.draw_rect(ce_r, Palette.VIOLET, false, 1.5)
	Palette.draw_text(_canvas, Palette.font_bold, ce_r.position + Vector2(12, 22), "特征分布对齐：min H(P_t, P_s)", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.VIOLET)
	Palette.draw_text(_canvas, Palette.font_ui, ce_r.position + Vector2(12, 42), "看局部的 Student 必须猜出全局解剖语义！", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MAIN)

	# Divider
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# Right panel: Emergent Zero-Label [CLS] Self-Attention Map
	var rx := split_x + 16.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 涌现出的 [CLS] 病灶注意图（Epoch %d）" % _dino_epoch, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)

	var map_sz := minf(rw - 16.0, sz.y - 104.0)
	var mx := rx + (rw - map_sz) * 0.5
	var my := 48.0
	var cell := map_sz / float(G)
	for r in range(G):
		for c in range(G):
			var base_v := _patch_anatomy_val(r, c)
			var attn := _dino_attn_weight(r, c, _dino_epoch)
			var bg := Color(base_v * 0.45, base_v * 0.55, base_v * 0.70, 1.0)
			var heat := Color(0.98, 0.72, 0.16, 1.0).lerp(Color(0.98, 0.26, 0.42, 1.0), attn)
			var col := bg.lerp(heat, clampf(attn * 0.88, 0.0, 0.92))
			var cr := Rect2(mx + float(c) * cell + 1.0, my + float(r) * cell + 1.0, cell - 2.0, cell - 2.0)
			_canvas.draw_rect(cr, col, true)

	_canvas.draw_rect(Rect2(mx, my, map_sz, map_sz), Palette.EMERALD if _dino_epoch >= 60 else Palette.PANEL_BORDER, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(mx, my + map_sz + 20.0), "全程 0 张分割标注：自注意力随训练自动锁定右肺结节！", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD if _dino_epoch >= 60 else Palette.TEXT_MUTED)
