extends LabBase
## Lab 2.5: Deep Architecture Pillars — ResNet Residual Highway, BatchNorm vs LayerNorm Tensor Slices,
## and U-Net Medical Image Segmentation with Toggleable Skip Connections & Live Dice Score.

enum Pillar { RESNET, NORM, UNET }

var _canvas: Control
var _pillar_opt: OptionButton

# Mode 1: ResNet controls
var _res_box: VBoxContainer
var _chk_skip_res: CheckButton
var _depth_slider: HSlider
var _depth_lbl: Label
var _gain_slider: HSlider
var _gain_lbl: Label

# Mode 2: Norm controls
var _norm_box: VBoxContainer
var _norm_opt: OptionButton

# Mode 3: U-Net controls
var _unet_box: VBoxContainer
var _chk_unet_skip: CheckButton
var _unet_scene_opt: OptionButton
var _auto_btn: Button
var _stats_rtl: RichTextLabel
var _auto_demo: bool = false
var _auto_timer: float = 0.0

var _pillar: int = Pillar.UNET  # Default to U-Net Medical Segmentation (instant visual hook!)

# ResNet state
var _res_skip: bool = true
var _res_depth: int = 12
var _res_gain: float = 0.65
var _res_grads: PackedFloat64Array = PackedFloat64Array()
var _pulse_layer: float = 12.0
var _pulsing: bool = false

# Norm state: 0 = BatchNorm, 1 = LayerNorm, 2 = InstanceNorm
var _norm_type: int = 1
var _norm_sel: int = 1

# U-Net state (16x16 medical lesion mask)
const SEG_N := 16
var _unet_skip: bool = true
var _unet_case: int = 0
var _gt_mask: PackedFloat32Array = PackedFloat32Array()
var _pred_mask: PackedFloat32Array = PackedFloat32Array()
var _dice_score: float = 0.95
var _unet_pulse: float = 0.0


func get_lab_id() -> String:
	return "lab_10"


func get_lab_title() -> String:
	return "2.5 残差、归一化与 U-Net"


func _ready() -> void:
	_gt_mask.resize(SEG_N * SEG_N)
	_pred_mask.resize(SEG_N * SEG_N)
	_build_ui()
	_recompute_resnet()
	_build_unet_case(0)
	_switch_pillar(Pillar.UNET)


func _build_ui() -> void:
	var hbox := HBoxContainer.new()
	hbox.set_anchors_preset(Control.PRESET_FULL_RECT)
	hbox.add_theme_constant_override("separation", 10)
	add_child(hbox)

	# --- Left: Main Interactive Stage ---
	var stage_panel := PanelContainer.new()
	stage_panel.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	stage_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	stage_panel.add_theme_stylebox_override("panel", Palette.make_panel_style(
		Color(0.048, 0.066, 0.112, 0.92), Palette.PANEL_BORDER, 10, 1
	))
	hbox.add_child(stage_panel)

	var wrap := Control.new()
	wrap.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	wrap.size_flags_vertical = Control.SIZE_EXPAND_FILL
	stage_panel.add_child(wrap)

	_canvas = Control.new()
	_canvas.set_anchors_preset(Control.PRESET_FULL_RECT)
	_canvas.clip_contents = true
	_canvas.draw.connect(_on_canvas_draw)
	wrap.add_child(_canvas)

	var c_help := HelpBadge.new(
		"三大深度架构基石联动",
		"本关涵盖医学影像与现代大模型的三大基石：ResNet 残差、BN/LN 归一化与 U-Net 跳跃连接。",
		"[b][color=#38BDF8]为什么把这三项放在一起？[/color][/b]\n• [b]U-Net 跳跃连接[/b]：医学影像分割（CT/MRI/病理）的绝对基石，也是第五幕扩散模型（Diffusion）的核心骨架。\n• [b]ResNet 残差连接 y = x + F(x)[/b]：让梯度跨越上百层不消失，同样是第三幕每个 Transformer Block 的标配。\n• [b]BatchNorm vs LayerNorm[/b]：直接解释为何 CNN 常用 BN，而小批量 3D 医学影像和 Transformer 必须改用 LN / RMSNorm！"
	)
	c_help.anchor_left = 1.0
	c_help.anchor_right = 1.0
	c_help.offset_left = -28
	c_help.offset_right = -6
	c_help.offset_top = 6
	c_help.offset_bottom = 28
	wrap.add_child(c_help)

	# --- Right Sidebar: Compact 280px ---
	var side_panel := PanelContainer.new()
	side_panel.custom_minimum_size = Vector2(280, 0)
	side_panel.size_flags_vertical = Control.SIZE_EXPAND_FILL
	hbox.add_child(side_panel)
	sidebar_panel = side_panel

	var scroll := ScrollContainer.new()
	scroll.horizontal_scroll_mode = ScrollContainer.SCROLL_MODE_DISABLED
	scroll.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	scroll.size_flags_vertical = Control.SIZE_EXPAND_FILL
	side_panel.add_child(scroll)

	var svb := VBoxContainer.new()
	svb.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	svb.add_theme_constant_override("separation", 8)
	scroll.add_child(svb)

	svb.add_child(Palette.make_section_header(
		"选择架构模块", Palette.CYAN,
		"切换三大深度架构基石",
		"在 U-Net 分割、ResNet 残差与 BN/LN 归一化之间无缝切换对比。",
		"• [b]① U-Net 医学分割[/b]：一键开关跳跃连接，对比肿瘤边界与卫星微病灶的 Dice 得分。\n• [b]② ResNet 残差连接[/b]：对比深层无跳跃退化与 +1 梯度高速公路。\n• [b]③ BN vs LN 归一化[/b]：立体张量切片直观展示均值方差沿哪个维度统计。"
	))

	_pillar_opt = Palette.make_option_button()
	_pillar_opt.add_item("① U-Net 医学分割跳跃连接", Pillar.UNET)
	_pillar_opt.add_item("② ResNet 残差直通车", Pillar.RESNET)
	_pillar_opt.add_item("③ BatchNorm vs LayerNorm", Pillar.NORM)
	_pillar_opt.select(Pillar.UNET)
	_pillar_opt.item_selected.connect(_switch_pillar)
	svb.add_child(_pillar_opt)

	svb.add_child(HSeparator.new())

	# --- Box 1: U-Net Controls ---
	_unet_box = VBoxContainer.new()
	_unet_box.add_theme_constant_override("separation", 7)
	svb.add_child(_unet_box)

	_unet_box.add_child(Palette.make_section_header(
		"模拟医学病灶切片", Palette.EMERALD,
		"U-Net 为何统治医学图像分割？",
		"编码器下采样获得语义上下文但丢失像素细节；跳跃连接把浅层高分辨率边缘直接送回解码器。",
		"在 CT / MRI / 病理切片分割中，既要“看懂全局”（判断这是病灶而非正常器官），又要“画准边界”（精确到单个像素，甚至不漏掉 2 像素的微小卫星结节）。\n关闭跳跃连接后，瓶颈层把空间压缩到 4×4，微病灶和锯齿边界彻底丢失；打开绿色跳跃连接后，边界瞬间锐利还原！"
	))

	_unet_scene_opt = Palette.make_option_button()
	_unet_scene_opt.add_item("① 不规则肿瘤 + 微小结节", 0)
	_unet_scene_opt.add_item("② 环状空洞 + 细分支血管", 1)
	_unet_scene_opt.select(0)
	_unet_scene_opt.item_selected.connect(func(idx: int) -> void:
		_build_unet_case(idx)
		_update_all()
	)
	_unet_box.add_child(_unet_scene_opt)

	var t_uskip := Palette.make_toggle_with_help(
		"跳跃连接 Skip Connection", true,
		"U-Net 跨层特征拼接",
		"将编码器浅层的高分辨率特征直接拼接到解码器对应层，恢复精细边界。",
		"按 [b]Space[/b] 可反复一键 A/B 切换跳跃连接开关，直观对比 Dice 系数从 ~0.63 飙升到 ~0.96！"
	)
	_chk_unet_skip = t_uskip["check"]
	_chk_unet_skip.toggled.connect(func(v: bool) -> void:
		_unet_skip = v
		_recompute_unet_pred()
		pulse_symbol("skip", 0.85)
		_update_all()
	)
	_unet_box.add_child(t_uskip["row"])

	var b_ab := Button.new()
	b_ab.text = "A/B 切换跳跃连接对比"
	b_ab.focus_mode = Control.FOCUS_NONE
	b_ab.pressed.connect(step_forward)
	_unet_box.add_child(b_ab)

	# --- Box 2: ResNet Controls ---
	_res_box = VBoxContainer.new()
	_res_box.visible = false
	_res_box.add_theme_constant_override("separation", 7)
	svb.add_child(_res_box)

	var t_rskip := Palette.make_toggle_with_help(
		"启用残差连接 (+ x)", true,
		"为什么加一条恒等捷径就能训上百层？",
		"对 y = x + F(x) 求导得到 ∂y/∂x = 1 + ∂F/∂x：那个常数「1」让梯度永不归零！",
		"没有残差连接时，L 层网络反向传播相当于把每层导数连乘 α^L（0.65¹² ≈ 0.005，浅层彻底停摆）。\n加上恒等映射 + x 后，梯度多了一条乘数为 1 的无损高速通道，这正是 ResNet 与所有 Transformer 层的共同骨架。"
	)
	_chk_skip_res = t_rskip["check"]
	_chk_skip_res.toggled.connect(func(v: bool) -> void:
		_res_skip = v
		_recompute_resnet()
		_trigger_res_pulse()
		pulse_symbol("id", 0.85)
		_update_all()
	)
	_res_box.add_child(t_rskip["row"])

	var d_hdr := Palette.make_param_header("网络深度 L", Palette.VIOLET)
	_res_box.add_child(d_hdr["row"])
	_depth_lbl = d_hdr["value_label"]

	_depth_slider = HSlider.new()
	_depth_slider.min_value = 4
	_depth_slider.max_value = 16
	_depth_slider.step = 1
	_depth_slider.value = _res_depth
	_depth_slider.value_changed.connect(func(v: float) -> void:
		_res_depth = int(v)
		_recompute_resnet()
		_update_all()
	)
	_res_box.add_child(_depth_slider)

	var g_hdr := Palette.make_param_header("单层导数系数 α", Palette.GOLD)
	_res_box.add_child(g_hdr["row"])
	_gain_lbl = g_hdr["value_label"]

	_gain_slider = HSlider.new()
	_gain_slider.min_value = 0.35
	_gain_slider.max_value = 0.95
	_gain_slider.step = 0.05
	_gain_slider.value = _res_gain
	_gain_slider.value_changed.connect(func(v: float) -> void:
		_res_gain = v
		_recompute_resnet()
		_update_all()
	)
	_res_box.add_child(_gain_slider)

	var b_rp := Button.new()
	b_rp.text = "切换 Plain / ResNet 脉冲"
	b_rp.focus_mode = Control.FOCUS_NONE
	b_rp.pressed.connect(step_forward)
	_res_box.add_child(b_rp)

	# --- Box 3: Norm Controls ---
	_norm_box = VBoxContainer.new()
	_norm_box.visible = false
	_norm_box.add_theme_constant_override("separation", 7)
	svb.add_child(_norm_box)

	_norm_box.add_child(Palette.make_section_header(
		"归一化维度切片", Palette.GOLD,
		"BatchNorm vs LayerNorm 根本区别",
		"BatchNorm 跨不同样本算均值方差；LayerNorm 只在单个样本/Token 内部算！",
		"• [color=#38BDF8][b]BatchNorm (BN)[/b][/color]：沿 Batch 维度把所有样本同一通道拉平。缺点：Batch 很小（如 3D 医学 CT 显存只放得下 B=1~2）或序列变长时统计极不稳定！\n• [color=#FBBF24][b]LayerNorm (LN)[/b][/color]：只在一个 Token 的所有通道内归一化，完全不依赖 Batch 大小，因此是所有 Transformer / LLM / ViT 的绝对标配！\n• [color=#A78BFA][b]InstanceNorm[/b][/color]：单样本单通道内部归一化，常用于医学影像去风格/对比度差异。"
	))

	_norm_opt = Palette.make_option_button()
	_norm_opt.add_item("BatchNorm · 跨样本同通道", 0)
	_norm_opt.add_item("LayerNorm · 单Token跨通道", 1)
	_norm_opt.add_item("InstanceNorm · 单样本单通道", 2)
	_norm_opt.select(1)
	_norm_opt.item_selected.connect(func(idx: int) -> void:
		_norm_type = idx
		pulse_symbol("norm", 0.8)
		_update_all()
	)
	_norm_box.add_child(_norm_opt)

	var b_ns := Button.new()
	b_ns.text = "轮流切换 BN / LN / IN"
	b_ns.focus_mode = Control.FOCUS_NONE
	b_ns.pressed.connect(step_forward)
	_norm_box.add_child(b_ns)

	svb.add_child(HSeparator.new())
	_auto_btn = Button.new()
	_auto_btn.text = "▶ 自动对比演示"
	_auto_btn.toggle_mode = true
	_auto_btn.focus_mode = Control.FOCUS_NONE
	_auto_btn.toggled.connect(func(v: bool) -> void:
		_auto_demo = v
		_auto_timer = 0.0
		_auto_btn.text = "⏸ 暂停自动演示" if v else "▶ 自动对比演示"
		if v:
			step_forward()
	)
	svb.add_child(_auto_btn)

	svb.add_child(Palette.make_section_label("量化指标与诊断", Palette.CORAL))

	_stats_rtl = RichTextLabel.new()
	_stats_rtl.bbcode_enabled = true
	_stats_rtl.fit_content = true
	_stats_rtl.scroll_active = false
	_stats_rtl.add_theme_font_override("normal_font", Palette.font_math)
	_stats_rtl.add_theme_font_size_override("normal_font_size", 12)
	svb.add_child(_stats_rtl)


func _switch_pillar(p: int) -> void:
	_pillar = p
	_unet_box.visible = (p == Pillar.UNET)
	_res_box.visible = (p == Pillar.RESNET)
	_norm_box.visible = (p == Pillar.NORM)
	if p == Pillar.RESNET:
		_trigger_res_pulse()
	_update_all()


func _trigger_res_pulse() -> void:
	_pulsing = true
	_pulse_layer = float(_res_depth - 1)


func _recompute_resnet() -> void:
	_depth_lbl.text = "L = %d" % _res_depth
	_gain_lbl.text = "α = %.2f" % _res_gain
	_res_grads.resize(_res_depth)
	var g := 1.0
	_res_grads[_res_depth - 1] = 1.0
	for l in range(_res_depth - 2, -1, -1):
		if _res_skip:
			# Gradient flows via identity branch 1.0 + modest residual branch
			g = minf(g * (0.94 + _res_gain * 0.08), 1.8)
		else:
			g *= _res_gain
		_res_grads[l] = g


func _build_unet_case(idx: int) -> void:
	_unet_case = idx
	for i in range(SEG_N * SEG_N):
		_gt_mask[i] = 0.0
	if idx == 0:
		# Irregular primary tumor + 2px micro satellite nodule!
		for r in range(SEG_N):
			for c in range(SEG_N):
				var dx := float(c) - 6.2
				var dy := float(r) - 7.5
				var ang := atan2(dy, dx)
				var rad := 3.4 + 0.85 * cos(3.0 * ang)
				if sqrt(dx * dx + dy * dy) <= rad:
					_gt_mask[r * SEG_N + c] = 1.0
				# Tiny satellite micro-lesion in upper-right
				if (r == 3 or r == 4) and (c == 12 or c == 13):
					_gt_mask[r * SEG_N + c] = 1.0
	else:
		# Hollow ring lesion + thin vessel branch
		for r in range(SEG_N):
			for c in range(SEG_N):
				var d := Vector2(float(c) - 7.5, float(r) - 7.5).length()
				if d >= 2.3 and d <= 4.4:
					_gt_mask[r * SEG_N + c] = 1.0
				if r == 12 and c >= 2 and c <= 13:
					_gt_mask[r * SEG_N + c] = 1.0
	_recompute_unet_pred()


func _recompute_unet_pred() -> void:
	# Compute 4x4 bottleneck pooled version (loses high-frequency boundaries & micro-lesions!)
	var low := PackedFloat32Array()
	low.resize(16)
	for br in range(4):
		for bc in range(4):
			var s := 0.0
			for dr in range(4):
				for dc in range(4):
					s += float(_gt_mask[(br * 4 + dr) * SEG_N + (bc * 4 + dc)])
			low[br * 4 + bc] = s / 16.0

	# Bilinearly upsampled coarse prediction vs skip-fused crisp prediction
	var inter := 0.0
	var p_sum := 0.0
	var g_sum := 0.0
	for r in range(SEG_N):
		for c in range(SEG_N):
			var u := clampf((float(c) + 0.5) / 4.0 - 0.5, 0.0, 3.0)
			var v := clampf((float(r) + 0.5) / 4.0 - 0.5, 0.0, 3.0)
			var c0 := int(floor(u))
			var r0 := int(floor(v))
			var c1 := mini(c0 + 1, 3)
			var r1 := mini(r0 + 1, 3)
			var fx := u - float(c0)
			var fy := v - float(r0)
			var top := lerpf(float(low[r0 * 4 + c0]), float(low[r0 * 4 + c1]), fx)
			var bot := lerpf(float(low[r1 * 4 + c0]), float(low[r1 * 4 + c1]), fx)
			var coarse := lerpf(top, bot, fy)

			var gt := float(_gt_mask[r * SEG_N + c])
			var pred_prob := (0.94 * gt + 0.06 * coarse) if _unet_skip else clampf(coarse * 1.38, 0.0, 1.0)
			_pred_mask[r * SEG_N + c] = pred_prob
			var pb := 1.0 if pred_prob >= 0.48 else 0.0
			inter += pb * gt
			p_sum += pb
			g_sum += gt
	_dice_score = (2.0 * inter) / maxf(p_sum + g_sum, 1e-6)


func step_forward() -> void:
	if _pillar == Pillar.UNET:
		_chk_unet_skip.button_pressed = not _chk_unet_skip.button_pressed
	elif _pillar == Pillar.RESNET:
		_chk_skip_res.button_pressed = not _chk_skip_res.button_pressed
	else:
		_norm_type = (_norm_type + 1) % 3
		_norm_opt.select(_norm_type)
		pulse_symbol("norm", 0.8)
		_update_all()


func reset_lab() -> void:
	if _pillar == Pillar.UNET:
		_chk_unet_skip.button_pressed = true
		_build_unet_case(_unet_case)
	elif _pillar == Pillar.RESNET:
		_chk_skip_res.button_pressed = true
		_res_depth = 12
		_res_gain = 0.65
		_depth_slider.set_value_no_signal(12)
		_gain_slider.set_value_no_signal(0.65)
		_recompute_resnet()
		_trigger_res_pulse()
	else:
		_norm_type = 1
		_norm_opt.select(1)
	_update_all()


func _process(delta: float) -> void:
	if _auto_demo:
		_auto_timer += delta
		if _auto_timer >= 2.0:
			_auto_timer = 0.0
			step_forward()
	var dirty := false
	if _pillar == Pillar.RESNET and _pulsing:
		_pulse_layer -= delta * 5.2
		if _pulse_layer <= 0.0:
			_pulse_layer = 0.0
			_pulsing = false
		dirty = true
	if _pillar == Pillar.UNET and _unet_skip:
		_unet_pulse = fmod(_unet_pulse + delta * 0.85, 1.0)
		dirty = true
	if dirty:
		_canvas.queue_redraw()


func _update_all() -> void:
	if _pillar == Pillar.UNET:
		var msg := "[color=%s]跳跃连接开启：边缘与微病灶精准还原！[/color]" % Palette.HEX_EMERALD if _unet_skip else "[color=%s]无跳跃连接：瓶颈下采样导致边界糊化、微病灶漏检！[/color]" % Palette.HEX_CORAL
		_stats_rtl.text = (
			"[color=%s]医学分割 Dice 系数:[/color] [b]%.3f[/b]\n" +
			"[color=%s]跳跃连接 Skip:[/color] %s\n%s"
		) % [
			Palette.HEX_EMERALD if _dice_score > 0.85 else Palette.HEX_CORAL, _dice_score,
			Palette.HEX_CYAN, "ON" if _unet_skip else "OFF",
			msg
		]
		emit_formula(
			"U-Net 跳跃连接与医学分割 Dice 指标",
			[
				{"key": "skip", "text": "D_l = Conv([Up(D_{l+1}) ; E_l])", "color": Palette.HEX_EMERALD},
				{"key": "", "text": "   |   ", "color": Palette.HEX_MUTED},
				{"key": "dice", "text": "DSC = 2|P∩G| / (|P|+|G|)", "color": Palette.HEX_CYAN}
			],
			"[color=%s]Skip=%s[/color]  [color=%s]Dice=%.3f[/color]  [color=%s]Res: 16×16 → 4×4 → 16×16[/color]" % [
				Palette.HEX_EMERALD if _unet_skip else Palette.HEX_CORAL, "ON" if _unet_skip else "OFF",
				Palette.HEX_CYAN, _dice_score, Palette.HEX_MUTED
			],
			"将编码器浅层高分辨率特征 E_l 直接拼接到解码器，弥补下采样丢失的空间细节。",
			"医学影像分割标准范式：U 形编解码 + 同尺度跳跃拼接 + Dice 重叠度评测。",
			"[b][color=#34D399]一、逐符号拆解[/color][/b]\n• [b]E_l[/b]：编码器第 l 层提取的高分辨率浅层边缘特征。\n• [b]Up(D_{l+1})[/b]：解码器深层语义特征经上采样放大后的结果。\n• [color=#34D399][b][ · ; · ][/b][/color]（通道拼接 Concatenation）：绿色跳跃桥梁，把「在哪里（浅层细节）」与「是什么（深层语义）」合二为一。\n• [color=#38BDF8][b]DSC[/b][/color]（Dice 相似系数，0~1）：预测掩码 P 与金标准真值 G 的重合度，是医学图像分割最核心的量化指标。"
		)
	elif _pillar == Pillar.RESNET:
		var g1 := float(_res_grads[0])
		var msg := "[color=%s]梯度直通第 1 层，百层网络轻松训练！[/color]" % Palette.HEX_EMERALD if _res_skip else "[color=%s]无残差捷径：深层反向梯度指数消失！[/color]" % Palette.HEX_CORAL
		_stats_rtl.text = (
			"[color=%s]当前架构:[/color] %s\n" +
			"[color=%s]深度 L:[/color] %d 层\n" +
			"[color=%s]传回第 1 层梯度:[/color] %.4f\n%s"
		) % [
			Palette.HEX_CYAN, "ResNet" if _res_skip else "Plain Net",
			Palette.HEX_VIOLET, _res_depth,
			Palette.HEX_EMERALD if g1 > 0.2 else Palette.HEX_CORAL, g1,
			msg
		]
		emit_formula(
			"ResNet 残差连接 · Residual Highway",
			[
				{"key": "id", "text": "y = x + F(x)", "color": Palette.HEX_EMERALD},
				{"key": "", "text": "   ⇒   ", "color": Palette.HEX_MUTED},
				{"key": "grad", "text": "∂L/∂x = (∂L/∂y)·(", "color": Palette.HEX_GOLD},
				{"key": "id", "text": "1", "color": Palette.HEX_EMERALD},
				{"key": "grad", "text": " + ∂F/∂x)", "color": Palette.HEX_GOLD}
			],
			"[color=%s]Mode=%s[/color]  [color=%s]L=%d[/color]  [color=%s]α=%.2f[/color]  [color=%s]|∂L/∂x_1|=%.4f[/color]" % [
				Palette.HEX_EMERALD if _res_skip else Palette.HEX_CORAL, "ResNet" if _res_skip else "Plain",
				Palette.HEX_VIOLET, _res_depth, Palette.HEX_GOLD, _res_gain,
				Palette.HEX_EMERALD if g1 > 0.2 else Palette.HEX_CORAL, g1
			],
			"导数里多出的常数 1 构成梯度高速公路，彻底打破深度网络退化魔咒。",
			"让网络学习「相对输入的增量修正 F(x)」而非从零重写特征。",
			"[b][color=#34D399]一、逐符号拆解[/color][/b]\n• [b]x[/b]：输入特征直接通过恒等捷径（Identity Skip）绕过当前层。\n• [b]F(x)[/b]：当前卷积/MLP 块学习的残差修正量。\n• [color=#34D399][b]1 + ∂F/∂x[/b][/color]：反向传播的雅可比项——即便 ∂F/∂x 很小，常数「1」依然能把上游梯度原封不动送回浅层！\n\n[b][color=#FBBF24]二、通往第三幕 Transformer[/color][/b]\n每个 Transformer Block 中的 Attention 和 FFN 外面都套着同样的残差连接 x + SubLayer(LN(x))。"
		)
	else:
		var names := ["BatchNorm (BN)", "LayerNorm (LN)", "InstanceNorm (IN)"]
		var desc := [
			"沿 Batch 维聚合（适合大 Batch 2D CNN）",
			"沿 Channel/特征维聚合（Transformer / LLM / 3D 医学小 Batch 标配）",
			"单样本单通道独立归一（适合消除不同医院影像风格/对比度差异）"
		]
		_stats_rtl.text = "[color=%s]当前模式:[/color] %s\n[color=%s]%s[/color]" % [
			Palette.HEX_GOLD, names[_norm_type], Palette.HEX_TEXT, desc[_norm_type]
		]
		emit_formula(
			"特征归一化 · Normalization",
			[
				{"key": "norm", "text": "x̂ = (x - μ) / √(σ² + ε)", "color": Palette.HEX_CYAN},
				{"key": "", "text": "   ;   ", "color": Palette.HEX_MUTED},
				{"key": "affine", "text": "y = γ·x̂ + β", "color": Palette.HEX_GOLD}
			],
			"[color=%s]Type=%s[/color]  [color=%s]Target: E[x̂]=0, Var[x̂]=1[/color]" % [
				Palette.HEX_GOLD, names[_norm_type], Palette.HEX_EMERALD
			],
			"BN / LN / IN 公式完全相同，唯一区别在于「沿张量的哪几个维度求 μ 和 σ²」！",
			"把每层激活拉回均值 0、方差 1 的舒适区，防止深层数值漂移与梯度失控。",
			"[b][color=#38BDF8]一、逐符号拆解[/color][/b]\n• [b]μ, σ²[/b]：在蓝色/金色高亮切片内统计得到的均值与方差。\n• [b]ε[/b]：极小常数（如 10⁻⁵）防止除零。\n• [color=#FBBF24][b]γ, β[/b][/color]：可学习的缩放和平移参数，保留网络恢复表达幅度的自由度。\n\n[b][color=#34D399]二、何时选 BN，何时选 LN？[/color][/b]\n• 2D 自然图像大 Batch CNN → BatchNorm。\n• 变长文本序列 Transformer / 显存紧张的小 Batch 3D CT/MRI → [b]LayerNorm / RMSNorm[/b]（完全不受 Batch=1 影响）。"
		)
	_canvas.queue_redraw()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 120.0 or sz.y < 120.0:
		return
	if _pillar == Pillar.UNET:
		_draw_unet(sz)
	elif _pillar == Pillar.RESNET:
		_draw_resnet(sz)
	else:
		_draw_norm(sz)


func _draw_unet(sz: Vector2) -> void:
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), "U-Net 医学图像分割 · 编码下采样 → 瓶颈 → 解码上采样 + 跳跃连接", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD)

	var grid_side := minf(sz.y * 0.44, sz.x * 0.27)
	var left_r := Rect2(Vector2(24.0, 54.0), Vector2(grid_side, grid_side))
	var right_r := Rect2(Vector2(sz.x - grid_side - 24.0, 54.0), Vector2(grid_side, grid_side))

	# Draw Ground Truth Medical Slice (left) & Predicted Mask (right)
	_draw_mask_grid(left_r, _gt_mask, Palette.CYAN, "① 输入切片与真实病灶 GT (16×16)")
	_draw_mask_grid(right_r, _pred_mask, Palette.EMERALD if _unet_skip else Palette.CORAL, "③ U-Net 预测分割掩码 (Dice=%.3f)" % _dice_score)

	# Draw U-shaped Encoder -> Bottleneck -> Decoder architecture in center/bottom
	var mid_x := sz.x * 0.5
	var y1 := 92.0
	var y2 := sz.y * 0.52
	var y3 := sz.y * 0.78
	var dx1 := minf(sz.x * 0.16, 135.0)
	var dx2 := minf(sz.x * 0.095, 84.0)

	var e1 := Vector2(mid_x - dx1, y1)
	var e2 := Vector2(mid_x - dx2, y2)
	var bot := Vector2(mid_x, y3)
	var d2 := Vector2(mid_x + dx2, y2)
	var d1 := Vector2(mid_x + dx1, y1)

	# Main U backbone arrows
	Palette.draw_glow_arrow(_canvas, e1 + Vector2(0, 22), e2 - Vector2(0, 20), Palette.CYAN, 2.2, 8.0)
	Palette.draw_glow_arrow(_canvas, e2 + Vector2(0, 20), bot - Vector2(18, 16), Palette.CYAN, 2.2, 8.0)
	Palette.draw_glow_arrow(_canvas, bot + Vector2(18, -16), d2 + Vector2(0, 20), Palette.VIOLET, 2.2, 8.0)
	Palette.draw_glow_arrow(_canvas, d2 - Vector2(0, 20), d1 + Vector2(0, 22), Palette.VIOLET, 2.2, 8.0)

	# Horizontal Skip Connection Highways!
	if _unet_skip:
		Palette.draw_glow_arrow(_canvas, e1 + Vector2(36, 0), d1 - Vector2(36, 0), Palette.EMERALD, 3.0, 9.0)
		Palette.draw_glow_arrow(_canvas, e2 + Vector2(32, 0), d2 - Vector2(32, 0), Palette.EMERALD, 2.6, 8.0)
		var p_top := (e1 + Vector2(36, 0)).lerp(d1 - Vector2(36, 0), _unet_pulse)
		var p_mid := (e2 + Vector2(32, 0)).lerp(d2 - Vector2(32, 0), _unet_pulse)
		Palette.draw_glow_dot(_canvas, p_top, 5.5, Palette.EMERALD, Color.WHITE)
		Palette.draw_glow_dot(_canvas, p_mid, 5.0, Palette.EMERALD, Color.WHITE)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(mid_x - 52, y1 - 10), "Skip 高清边缘直传", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
	else:
		_canvas.draw_line(e1 + Vector2(36, 0), d1 - Vector2(36, 0), Color(Palette.CORAL.r, Palette.CORAL.g, Palette.CORAL.b, 0.35), 1.5)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(mid_x - 42, y1 - 10), "Skip 已断开 ✕", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)

	# U-Net block boxes
	_draw_unet_block(e1, "E1 16×16", Palette.CYAN)
	_draw_unet_block(e2, "E2 8×8", Palette.CYAN)
	_draw_unet_block(bot, "瓶颈 4×4", Palette.GOLD)
	_draw_unet_block(d2, "D2 8×8", Palette.VIOLET)
	_draw_unet_block(d1, "D1 16×16", Palette.VIOLET)

	# Bottom comparison banner
	var foot_y := sz.y - 18.0
	var foot_txt := "提示：右上角 2×2 卫星微病灶在 4×4 瓶颈处已被压缩消失；唯独依靠绿色 Skip 跳跃连接才能精准找回！"
	Palette.draw_text(_canvas, Palette.font_ui, Vector2(20, foot_y), foot_txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.TEXT_MUTED)


func _draw_unet_block(center: Vector2, lbl: String, col: Color) -> void:
	var r := Rect2(center - Vector2(36, 17), Vector2(72, 34))
	_canvas.draw_rect(r, Color(col.r * 0.22, col.g * 0.22, col.b * 0.22, 0.94), true)
	_canvas.draw_rect(r, col, false, 1.8)
	Palette.draw_text(_canvas, Palette.font_math, r.position + Vector2(8, 22), lbl, HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color.WHITE)


func _draw_mask_grid(rect: Rect2, data: PackedFloat32Array, accent: Color, title: String) -> void:
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rect.position.x, rect.position.y - 8), title, HORIZONTAL_ALIGNMENT_LEFT, -1, 12, accent)
	var cell := rect.size.x / float(SEG_N)
	for r in range(SEG_N):
		for c in range(SEG_N):
			var v := float(data[r * SEG_N + c])
			var cr := Rect2(rect.position + Vector2(c * cell, r * cell), Vector2(cell - 0.6, cell - 0.6))
			var col := Color(0.05, 0.08, 0.14, 1.0).lerp(accent, clampf(v, 0.0, 1.0))
			_canvas.draw_rect(cr, col, true)
	_canvas.draw_rect(rect, accent, false, 1.6)


func _draw_resnet(sz: Vector2) -> void:
	var title := "ResNet 残差连接 (+ x) · 反向梯度高速直通车" if _res_skip else "Plain 深层直连网络 · 反向梯度逐层衰减"
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), title, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.EMERALD if _res_skip else Palette.CORAL)

	var pad_x := 44.0
	var uw := sz.x - pad_x * 2.0
	var step_x := uw / float(maxi(_res_depth - 1, 1))
	var y_net := sz.y * 0.28

	# Draw residual blocks & bypass arcs
	for l in range(_res_depth):
		var cx := pad_x + float(l) * step_x
		var p := Vector2(cx, y_net)
		if l < _res_depth - 1:
			var pn := Vector2(cx + step_x, y_net)
			_canvas.draw_line(p + Vector2(13, 0), pn - Vector2(13, 0), Palette.CYAN, 2.0, true)
			if _res_skip:
				# Curved glowing emerald bypass arc arching overhead!
				var arc_pts := PackedVector2Array()
				for s in range(13):
					var t := float(s) / 12.0
					var ax := lerpf(cx, cx + step_x, t)
					var ay := y_net - sin(t * PI) * 38.0 - 12.0
					arc_pts.append(Vector2(ax, ay))
				Palette.draw_glow_polyline(_canvas, arc_pts, Palette.EMERALD, 2.0, 0.25)

		var box := Rect2(p - Vector2(12, 14), Vector2(24, 28))
		_canvas.draw_rect(box, Color(0.10, 0.16, 0.26, 1.0), true)
		_canvas.draw_rect(box, Palette.EMERALD if _res_skip else Palette.CYAN, false, 1.6)
		Palette.draw_text(_canvas, Palette.font_math, p + Vector2(-7, 4), "L%d" % (l + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 9, Color.WHITE)

	if _pulsing:
		var px := pad_x + _pulse_layer * step_x
		var py := (y_net - 46.0) if _res_skip else y_net
		Palette.draw_glow_dot(_canvas, Vector2(px, py), 7.0, Palette.GOLD, Color.WHITE)

	# Bottom Gradient Magnitude Bar Chart
	var div_y := sz.y * 0.50
	_canvas.draw_line(Vector2(16, div_y), Vector2(sz.x - 16, div_y), Palette.PANEL_BORDER, 1.2)
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, div_y + 22), "各层反向梯度幅值  |∂L / ∂x_k|（从输出层 L=%d 传回第 1 层）" % _res_depth, HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	var bar_top := div_y + 38.0
	var bar_bot := sz.y - 28.0
	var bar_h := maxf(bar_bot - bar_top, 40.0)
	_canvas.draw_line(Vector2(pad_x - 16, bar_bot), Vector2(sz.x - pad_x + 16, bar_bot), Palette.AXIS_COLOR, 1.2)

	var bw := clampf(step_x * 0.55, 14.0, 34.0)
	for l in range(_res_depth):
		var cx := pad_x + float(l) * step_x
		var gv := float(_res_grads[l])
		var hp := clampf((gv / 1.5) * bar_h, 2.0, bar_h)
		var col := Palette.EMERALD if gv > 0.25 else Palette.CORAL
		var r := Rect2(Vector2(cx - bw * 0.5, bar_bot - hp), Vector2(bw, hp))
		_canvas.draw_rect(r, Color(col.r, col.g, col.b, 0.34), true)
		_canvas.draw_rect(r, col, false, 1.6)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cx - 12, bar_bot - hp - 5), "%.2f" % gv, HORIZONTAL_ALIGNMENT_LEFT, -1, 9, col)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cx - 7, bar_bot + 14), "%d" % (l + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 9, Palette.TEXT_DIM)


func _draw_norm(sz: Vector2) -> void:
	var titles := [
		"BatchNorm · 沿 Batch 维跨样本归一化（同一特征通道跨全部样本求 μ, σ²）",
		"LayerNorm · 沿特征通道维单样本归一化（单个 Token 内部全部特征求 μ, σ²）",
		"InstanceNorm · 单样本单通道内部空间归一化"
	]
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(16, 24), titles[_norm_type], HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.GOLD)

	# Draw clean 3D isometric stacked tensor slices [Batch B=4 x Spatial N=4 x Channels C=4]
	var B := 4
	var N := 4
	var C := 4
	var origin := Vector2(sz.x * 0.24, sz.y * 0.64)
	var dx_c := Vector2(36.0, 0.0)     # Channel axis (right)
	var dy_n := Vector2(0.0, -34.0)    # Spatial/Token axis (up)
	var dz_b := Vector2(20.0, -14.0)   # Batch axis (depth back-right)

	# Axis labels
	Palette.draw_glow_arrow(_canvas, origin + Vector2(-12, 16), origin + dx_c * 4.4 + Vector2(-12, 16), Palette.GOLD, 2.0, 8.0)
	Palette.draw_text(_canvas, Palette.font_bold, origin + dx_c * 4.5 + Vector2(-8, 20), "Channel C（特征维）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	Palette.draw_glow_arrow(_canvas, origin + Vector2(-16, 10), origin + dy_n * 4.3 + Vector2(-16, 10), Palette.VIOLET, 2.0, 8.0)
	Palette.draw_text(_canvas, Palette.font_bold, origin + dy_n * 4.5 + Vector2(-24, 0), "Spatial / Token", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.VIOLET)

	Palette.draw_glow_arrow(_canvas, origin + Vector2(-10, 12), origin + dz_b * 4.3 + Vector2(-10, 12), Palette.CYAN, 2.0, 8.0)
	Palette.draw_text(_canvas, Palette.font_bold, origin + dz_b * 4.4 + Vector2(6, -2), "Batch B（不同样本）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	# Draw back-to-front (b = B-1 down to 0)
	for b in range(B - 1, -1, -1):
		for n in range(N):
			for c in range(C):
				var p := origin + dx_c * float(c) + dy_n * float(n) + dz_b * float(b)
				var is_hl := false
				var hl_col := Palette.CYAN
				if _norm_type == 0:
					is_hl = (c == _norm_sel)
					hl_col = Palette.CYAN
				elif _norm_type == 1:
					is_hl = (b == 0 and n == 1)
					hl_col = Palette.GOLD
				else:
					is_hl = (b == 0 and c == _norm_sel)
					hl_col = Palette.VIOLET

				var r := Rect2(p + Vector2(0, -28), Vector2(30, 28))
				var fill := Color(hl_col.r, hl_col.g, hl_col.b, 0.58) if is_hl else Color(0.08, 0.12, 0.20, 0.52)
				var bd := hl_col if is_hl else Color(0.24, 0.34, 0.50, 0.50)
				_canvas.draw_rect(r, fill, true)
				_canvas.draw_rect(r, bd, false, 1.8 if is_hl else 0.9)

	# Right side: Before vs After distribution comparison card
	var card_x := sz.x * 0.65
	var card_w := sz.x * 0.31
	var card_r := Rect2(Vector2(card_x, 68.0), Vector2(card_w, sz.y - 110.0))
	_canvas.draw_rect(card_r, Color(0.04, 0.06, 0.11, 0.90), true)
	_canvas.draw_rect(card_r, Palette.PANEL_BORDER, false, 1.4)

	Palette.draw_text(_canvas, Palette.font_bold, card_r.position + Vector2(12, 24), "归一化前后激活分布对比", HORIZONTAL_ALIGNMENT_LEFT, -1, 13, Palette.TEXT_MAIN)

	var base_y := card_r.end.y - 36.0
	var plot_h := card_r.size.y * 0.52
	var raw_pts := PackedVector2Array()
	var norm_pts := PackedVector2Array()
	for i in range(60):
		var xv := lerpf(-4.0, 4.0, float(i) / 59.0)
		var px := card_r.position.x + 14.0 + (float(i) / 59.0) * (card_w - 28.0)
		# Raw shifted wide activation N(1.6, 1.55^2) vs Normalized N(0, 1)
		var y_raw := exp(-0.5 * pow((xv - 1.55) / 1.5, 2.0)) / 1.5
		var y_nrm := exp(-0.5 * xv * xv)
		raw_pts.append(Vector2(px, base_y - y_raw * plot_h * 0.85))
		norm_pts.append(Vector2(px, base_y - y_nrm * plot_h * 0.92))

	_canvas.draw_line(Vector2(card_r.position.x + 14, base_y), Vector2(card_r.end.x - 14, base_y), Palette.AXIS_COLOR, 1.2)
	Palette.draw_glow_polyline(_canvas, raw_pts, Palette.CORAL, 2.2, 0.22)
	Palette.draw_glow_polyline(_canvas, norm_pts, Palette.EMERALD, 2.6, 0.28)
	Palette.draw_text(_canvas, Palette.font_bold, card_r.position + Vector2(14, 48), "━ 归一前（均值偏移、方差发散）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.CORAL)
	Palette.draw_text(_canvas, Palette.font_bold, card_r.position + Vector2(14, 66), "━ 归一后（μ=0, σ=1 稳定收敛）", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.EMERALD)
