extends LabBase
## Lab 5.1: Vision Transformer (ViT) Patchify & 3D Volumetric CT Tubelets
## Mode 0: 2D Medical CT slice patchification (Patch Size P vs N tokens & O(N^2) cost)
## Mode 1: 3D Volumetric CT/MRI Tubelet tokenization (D x H x W -> 3D patches)

enum Mode { VIT_2D, VIT_3D }

const PATCH_SIZES: Array = [
	{"p": 32, "vis_g": 4,  "img": 256, "note": "极粗网格：仅 64 Token，但易漏掉微小结节"},
	{"p": 16, "vis_g": 6,  "img": 256, "note": "经典 ViT-B/16：256 Token，精度与算力平衡"},
	{"p": 8,  "vis_g": 8,  "img": 256, "note": "精细病理/影像：1024 Token，注意力算力暴涨 16×"},
	{"p": 4,  "vis_g": 12, "img": 256, "note": "超精细网格：4096 Token，O(N²) 算力高达 256×"},
]

const TUBE_PRESETS: Array = [
	{"pd": 4, "ph": 16, "vol_d": 64, "vol_hw": 256, "name": "4×16×16 立体块"},
	{"pd": 2, "ph": 16, "vol_d": 64, "vol_hw": 256, "name": "2×16×16 细层厚"},
	{"pd": 4, "ph": 8,  "vol_d": 64, "vol_hw": 256, "name": "4×8×8 高清体素"},
]

var _mode: int = Mode.VIT_2D
var _patch_idx: int = 1   # P = 16
var _tube_idx: int = 0
var _sel_patch: int = 14
var _active_slice: int = 2
var _pulse: float = 0.0
var _grid_rect: Rect2 = Rect2()

var _auto_demo := false
var _auto_timer := 0.0

var _canvas: Control
var _mode_opt: OptionButton
var _p2d_box: Control
var _patch_opt: OptionButton
var _p3d_box: Control
var _tube_opt: OptionButton
var _auto_btn: Button
var _status_lbl: Label


func get_lab_id() -> String:
	return "lab_23"


func get_lab_title() -> String:
	return "5.1 ViT 图像分块与 3D 医学体素 · 图像如何变成 Token"


func _ready() -> void:
	_build_ui()
	_update_formula()
	_update_status()


func _tokens_2d(idx: int) -> int:
	var ps: Dictionary = PATCH_SIZES[idx]
	var side: int = int(ps["img"]) / int(ps["p"])
	return side * side


func _tokens_3d(idx: int) -> int:
	var tp: Dictionary = TUBE_PRESETS[idx]
	var nd: int = int(tp["vol_d"]) / int(tp["pd"])
	var nh: int = int(tp["vol_hw"]) / int(tp["ph"])
	return nd * nh * nh


# Procedural medical chest CT slice intensity at normalized u,v in [0,1]
func _ct_intensity(u: float, v: float, slice_z: float = 0.5) -> float:
	var dx := (u - 0.5) * 1.05
	var dy := (v - 0.52) * 1.25
	var body := dx * dx + dy * dy
	if body > 0.23:
		return 0.04
	var base := 0.26
	# Left & Right lung dark cavities
	var ll := pow((u - 0.34) / 0.14, 2.0) + pow((v - 0.48) / 0.22, 2.0)
	var rl := pow((u - 0.66) / 0.14, 2.0) + pow((v - 0.48) / 0.22, 2.0)
	if ll < 1.0 or rl < 1.0:
		base = 0.10
	# Spine bright spot
	var sp := pow((u - 0.50) / 0.06, 2.0) + pow((v - 0.72) / 0.07, 2.0)
	if sp < 1.0:
		base = 0.65
	# Pulmonary nodule in right upper lung (peaks near middle slices)
	var z_fac := exp(-pow((slice_z - 0.50) / 0.28, 2.0))
	var nod := pow((u - 0.65) / 0.055, 2.0) + pow((v - 0.38) / 0.055, 2.0)
	if nod < 1.3:
		base = maxf(base, (0.35 + 0.62 * exp(-nod * 1.4)) * z_fac + 0.12)
	return clampf(base, 0.0, 1.0)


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
		"视觉分块维度",
		Palette.CYAN,
		"ViT 如何打通视觉与语言架构？",
		"把一张图像切成若干 P×P 小块（Patch），每个小块压平线性投影成 1 个「视觉词」送进 Transformer。",
		"[b][color=#38BDF8]一、为什么不能逐像素做注意力？[/color][/b]\n" +
		"一张 256×256 图像有 65,536 个像素，直接做自注意力矩阵大小高达 42 亿项！切成 16×16 的 Patch 后瞬间压缩到仅 256 个视觉 Token。\n\n" +
		"[b][color=#FBBF24]二、3D CT / MRI 医学体素分块[/color][/b]\n" +
		"临床 CT 往往有 64~512 层切片，3D ViT 用立体管块（Tubelet P_d×P_h×P_w）把三维空间打包成 Token，让模型直接捕捉跨层病灶连续形态。"
	))

	_mode_opt = Palette.make_option_button()
	_mode_opt.add_item("① 2D ViT 切片分块", Mode.VIT_2D)
	_mode_opt.add_item("② 3D CT 立体体素分块", Mode.VIT_3D)
	_mode_opt.selected = _mode
	_mode_opt.item_selected.connect(func(idx: int) -> void:
		_mode = idx
		_p2d_box.visible = (_mode == Mode.VIT_2D)
		_p3d_box.visible = (_mode == Mode.VIT_3D)
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	col.add_child(_mode_opt)

	# 2D Patch size selector
	_p2d_box = VBoxContainer.new()
	_p2d_box.add_theme_constant_override("separation", 6)
	col.add_child(_p2d_box)

	_p2d_box.add_child(Palette.make_section_header(
		"图块大小 P × P",
		Palette.GOLD,
		"分辨率与 O(N²) 算力的剧烈权衡",
		"Patch 边长减半，Token 数量暴涨 4 倍，自注意力计算量直接暴涨 16 倍！",
		"医学微小病灶（如 3mm 肺结节或眼底微动脉瘤）对小 Patch 很敏感，因此高分辨率医学 ViT 常结合 3.5 节的 FlashAttention 或层次窗口注意力。"
	))

	_patch_opt = Palette.make_option_button()
	for i in range(PATCH_SIZES.size()):
		var ps: Dictionary = PATCH_SIZES[i]
		_patch_opt.add_item("P = %d × %d" % [int(ps["p"]), int(ps["p"])], i)
	_patch_opt.selected = _patch_idx
	_patch_opt.item_selected.connect(func(idx: int) -> void:
		_patch_idx = idx
		var g: int = int(PATCH_SIZES[_patch_idx]["vis_g"])
		_sel_patch = clampi(_sel_patch, 0, g * g - 1)
		_update_formula()
		_update_status()
		pulse_symbol("n", 0.55)
		_canvas.queue_redraw()
	)
	_p2d_box.add_child(_patch_opt)

	# 3D Tubelet selector
	_p3d_box = VBoxContainer.new()
	_p3d_box.add_theme_constant_override("separation", 6)
	_p3d_box.visible = false
	col.add_child(_p3d_box)

	_p3d_box.add_child(Palette.make_section_header(
		"3D 立体块规格",
		Palette.EMERALD,
		"三维医学影像 Token 爆炸",
		"在 64×256×256 CT 体积上切换不同 3D Tubelet 规格，观察三维 Token 数量变化。",
		"相比 2D 逐层独立切片，3D Tubelet 能直接编码结节在 Z 轴上的立体球形轮廓与毛刺延伸。"
	))

	_tube_opt = Palette.make_option_button()
	for i in range(TUBE_PRESETS.size()):
		_tube_opt.add_item(str(TUBE_PRESETS[i]["name"]), i)
	_tube_opt.selected = _tube_idx
	_tube_opt.item_selected.connect(func(idx: int) -> void:
		_tube_idx = idx
		_update_formula()
		_update_status()
		_canvas.queue_redraw()
	)
	_p3d_box.add_child(_tube_opt)

	var btn_row := HBoxContainer.new()
	btn_row.add_theme_constant_override("separation", 6)
	col.add_child(btn_row)

	var step_btn := Button.new()
	step_btn.text = "切换下一块"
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
		var interval := 0.95 if _mode == Mode.VIT_2D else 1.25
		if _auto_timer >= interval:
			_auto_timer = 0.0
			step_forward()
	_canvas.queue_redraw()


func step_forward() -> void:
	if _mode == Mode.VIT_2D:
		var g: int = int(PATCH_SIZES[_patch_idx]["vis_g"])
		_sel_patch = (_sel_patch + 3) % (g * g)
		if _auto_demo and _sel_patch < 3:
			_patch_idx = (_patch_idx + 1) % PATCH_SIZES.size()
			_patch_opt.selected = _patch_idx
			_sel_patch = 0
		pulse_symbol("z0", 0.5)
	else:
		_active_slice = (_active_slice + 1) % 6
		pulse_symbol("n3d", 0.5)
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func reset_lab() -> void:
	_auto_demo = false
	_auto_btn.set_pressed_no_signal(false)
	_auto_btn.text = "▶ 自动演示"
	_patch_idx = 1
	_patch_opt.selected = 1
	_tube_idx = 0
	_tube_opt.selected = 0
	_sel_patch = 14
	_active_slice = 2
	_update_formula()
	_update_status()
	_canvas.queue_redraw()


func _update_status() -> void:
	if _mode == Mode.VIT_2D:
		var ps: Dictionary = PATCH_SIZES[_patch_idx]
		var n := _tokens_2d(_patch_idx)
		var rel_cost := float(n * n) / float(256 * 256)
		_status_lbl.text = "256×256 切片 · Patch %d×%d\n总视觉 Token 数 N = %d（+1 [CLS]）\n相对 P=16 的注意力算力：%.2f×\n%s" % [
			int(ps["p"]), int(ps["p"]), n, rel_cost, ps["note"]
		]
	else:
		var tp: Dictionary = TUBE_PRESETS[_tube_idx]
		var n3 := _tokens_3d(_tube_idx)
		_status_lbl.text = "3D CT 体积：64 × 256 × 256\n立体块：%s\n总 3D Token 数 N = %d\n当前扫描层：第 %d / 6 组切片" % [
			tp["name"], n3, _active_slice + 1
		]


func _update_formula() -> void:
	if _mode == Mode.VIT_2D:
		var ps: Dictionary = PATCH_SIZES[_patch_idx]
		var n := _tokens_2d(_patch_idx)
		var tokens: Array = [
			{"key": "z0", "text": "z_0 = [x_CLS; x_p^1·E; …; x_p^N·E] + E_pos,   ", "color": Palette.HEX_CYAN},
			{"key": "n", "text": "N = (H·W) / P^2", "color": Palette.HEX_GOLD},
		]
		var sub := "H=W=256  |  P=%d  |  N=%d tokens  |  Attn Matrix = %dx%d" % [int(ps["p"]), n, n, n]
		var detail := "[b][color=#38BDF8]ViT 核心公式拆解[/color][/b]\n" + \
			"• [b]x_p^i · E[/b]：把第 i 个 P×P 小块拉平后过线性层，等价于步长等于 P、核大小等于 P 的一次卷积。\n" + \
			"• [color=#FBBF24][b]x_CLS[/b][/color]：排在最前面的可学习汇总 Token，经过多层全局自注意力后汇总整图语义用于诊断分类。\n" + \
			"• [b]E_pos[/b]：二维位置编码，告诉 Transformer 哪个块在左肺、哪个块在右肺。"
		emit_formula("ViT · 图像分块与位置嵌入", tokens, sub, "", "将 2D 医学影像切块并线性映射为序列 Token，直接复用 Transformer 骨架。", detail)
	else:
		var tp: Dictionary = TUBE_PRESETS[_tube_idx]
		var n3 := _tokens_3d(_tube_idx)
		var tokens: Array = [
			{"key": "n3d", "text": "N_3D = (D / P_d) · (H / P_h) · (W / P_w),   ", "color": Palette.HEX_EMERALD},
			{"key": "cost", "text": "Cost ~ O(N_3D^2)", "color": Palette.HEX_CORAL},
		]
		var sub := "Vol = 64x256x256  |  Tubelet = %dx%dx%d  |  N_3D = %d tokens" % [int(tp["pd"]), int(tp["ph"]), int(tp["ph"]), n3]
		var detail := "[b][color=#34D399]为什么 3D 医学影像基座极吃算力？[/color][/b]\n" + \
			"只要把平面块从 16×16 细化到 8×8，3D Token 总数立刻暴涨 4 倍（4096 → 16384），全局注意力矩阵直接暴涨 16 倍！"
		emit_formula("3D ViT · 医学立体体素分块", tokens, sub, "", "将 3D CT/MRI 体积划分为立体 Tubelet Token，直接建模三维病灶。", detail)


func _on_canvas_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and event.pressed and event.button_index == MOUSE_BUTTON_LEFT:
		var mb := event as InputEventMouseButton
		if _mode == Mode.VIT_2D and _grid_rect.has_point(mb.position):
			var g: int = int(PATCH_SIZES[_patch_idx]["vis_g"])
			var col_i := clampi(int((mb.position.x - _grid_rect.position.x) / (_grid_rect.size.x / float(g))), 0, g - 1)
			var row_i := clampi(int((mb.position.y - _grid_rect.position.y) / (_grid_rect.size.y / float(g))), 0, g - 1)
			_sel_patch = row_i * g + col_i
			_canvas.queue_redraw()
			return
		step_forward()


func _on_canvas_draw() -> void:
	var sz := _canvas.size
	if sz.x < 40 or sz.y < 40:
		return
	if _mode == Mode.VIT_2D:
		_draw_vit_2d(sz)
	else:
		_draw_vit_3d(sz)


func _draw_vit_2d(sz: Vector2) -> void:
	var pad := 16.0
	var ps: Dictionary = PATCH_SIZES[_patch_idx]
	var g: int = int(ps["vis_g"])
	var split_x := sz.x * 0.56

	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 胸部 CT 切块（点击任意图块观察压平投影为视觉 Token）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CYAN)

	var img_sz := minf(split_x - pad * 2.0 - 20.0, sz.y - 126.0)
	var gx := pad + (split_x - pad * 2.0 - img_sz) * 0.5
	var gy := 40.0
	_grid_rect = Rect2(gx, gy, img_sz, img_sz)

	# Draw 24x24 smooth procedural CT slice
	var sub_res := 24
	var sub_c := img_sz / float(sub_res)
	for r in range(sub_res):
		for c in range(sub_res):
			var v := _ct_intensity((float(c) + 0.5) / float(sub_res), (float(r) + 0.5) / float(sub_res), 0.5)
			var col := Color(v * 0.72, v * 0.88, minf(1.0, v * 1.08), 1.0)
			if v > 0.68:
				col = Color(0.95, 0.45, 0.52, 1.0) # highlight lung nodule warmly
			_canvas.draw_rect(Rect2(gx + float(c) * sub_c, gy + float(r) * sub_c, sub_c + 0.5, sub_c + 0.5), col, true)

	# Overlay Patch grid
	var cell := img_sz / float(g)
	var sel_r := _sel_patch / g
	var sel_c := _sel_patch % g
	for k in range(g + 1):
		var lx := gx + float(k) * cell
		var ly := gy + float(k) * cell
		_canvas.draw_line(Vector2(lx, gy), Vector2(lx, gy + img_sz), Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.55), 1.2)
		_canvas.draw_line(Vector2(gx, ly), Vector2(gx + img_sz, ly), Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.55), 1.2)

	var sel_rect := Rect2(gx + float(sel_c) * cell, gy + float(sel_r) * cell, cell, cell)
	_canvas.draw_rect(sel_rect, Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.25), true)
	_canvas.draw_rect(sel_rect, Palette.GOLD, false, 2.4)

	# Bottom left: Flattened 1D Token Sequence [CLS] + Patch Embeddings
	var seq_y := gy + img_sz + 24.0
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, seq_y - 6.0), "压平为 1D 序列输入 Transformer（金=[CLS] 汇总头，亮块=当前选中 Patch #%d）：" % (_sel_patch + 1), HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.GOLD)
	var show_k := 9
	var tw := minf((split_x - pad * 2.0 - float(show_k - 1) * 5.0) / float(show_k), 46.0)
	for i in range(show_k):
		var tr := Rect2(pad + float(i) * (tw + 5.0), seq_y + 4.0, tw, 32.0)
		var is_cls := (i == 0)
		var is_hl := (i == 1 + (_sel_patch % (show_k - 1)))
		var fc := Color(0.42, 0.30, 0.08, 0.95) if is_cls else (Color(0.14, 0.36, 0.48, 0.95) if is_hl else Color(0.08, 0.12, 0.20, 0.90))
		var bc := Palette.GOLD if (is_cls or is_hl) else Palette.CYAN
		_canvas.draw_rect(tr, fc, true)
		_canvas.draw_rect(tr, bc, false, 1.8 if (is_cls or is_hl) else 1.1)
		var txt := "CLS" if is_cls else ("P%d" % (_sel_patch + 1) if is_hl else ("P%d" % i))
		Palette.draw_text(_canvas, Palette.font_math, tr.position + Vector2(6, 21), txt, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)
		if is_hl:
			Palette.draw_glow_line(_canvas, sel_rect.get_center(), Vector2(tr.position.x + tw * 0.5, tr.position.y), Palette.GOLD, 1.8)

	# Divider
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)

	# Right panel: Patch Size vs O(N^2) Attention Cost Explosion
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② Patch 尺寸 vs 自注意力算力（对数条）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.CORAL)

	var cr := Rect2(rx, 40.0, rw, sz.y - 56.0)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var row_h := (cr.size.y - 36.0) / float(PATCH_SIZES.size())
	var cols := [Palette.EMERALD, Palette.CYAN, Palette.GOLD, Palette.CORAL]
	for i in range(PATCH_SIZES.size()):
		var item: Dictionary = PATCH_SIZES[i]
		var n := _tokens_2d(i)
		var cost_x := float(n * n) / float(64 * 64) # relative to P=32 (1x .. 4096x)
		var frac := clampf((log(maxf(cost_x, 1.0)) / log(2.0) + 1.0) / 13.5, 0.08, 1.0)
		var ry := cr.position.y + 22.0 + float(i) * row_h
		var active := (i == _patch_idx)
		if active:
			_canvas.draw_rect(Rect2(cr.position.x + 6, ry - 6, rw - 12, row_h - 6), Color(0.14, 0.22, 0.34, 0.45), true)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(cr.position.x + 12, ry + 10), "P = %d×%d   →   N = %d tokens" % [int(item["p"]), int(item["p"]), n], HORIZONTAL_ALIGNMENT_LEFT, -1, 11, cols[i] if active else Palette.TEXT_MAIN)
		var bw := (rw - 24.0) * frac
		_canvas.draw_rect(Rect2(cr.position.x + 12, ry + 20, bw, 18.0), cols[i], true)
		if active:
			_canvas.draw_rect(Rect2(cr.position.x + 12, ry + 20, bw, 18.0), Color.WHITE, false, 1.5)
		Palette.draw_text(_canvas, Palette.font_math, Vector2(cr.position.x + 16, ry + 33), "Attn %.0f×" % cost_x, HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color.WHITE)


func _draw_vit_3d(sz: Vector2) -> void:
	var pad := 16.0
	var split_x := sz.x * 0.58
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(pad, 24.0), "① 3D CT 多层切片堆栈与立体 Tubelet 分块（跨层捕捉三维结节）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.EMERALD)

	# Draw 6 isometric stacked CT slices along diagonal depth axis
	var n_slices := 6
	var sl_w := minf(split_x * 0.42, 175.0)
	var sl_h := sl_w * 0.72
	var base_x := pad + 42.0
	var base_y := sz.y * 0.56 - sl_h * 0.35

	for s in range(n_slices):
		var ox := base_x + float(s) * 28.0
		var oy := base_y - float(s) * 18.0
		var is_cur := (s == _active_slice)
		var z_val := float(s) / float(n_slices - 1)
		var r := Rect2(ox, oy, sl_w, sl_h)
		_canvas.draw_rect(r, Color(0.08, 0.14, 0.22, 0.92 if is_cur else 0.72), true)

		# Mini lung + nodule inside slice
		var nod_r := 14.0 * exp(-pow((z_val - 0.50) / 0.30, 2.0))
		_canvas.draw_circle(r.position + Vector2(sl_w * 0.34, sl_h * 0.48), sl_h * 0.22, Color(0.04, 0.07, 0.12, 0.9))
		_canvas.draw_circle(r.position + Vector2(sl_w * 0.66, sl_h * 0.48), sl_h * 0.22, Color(0.04, 0.07, 0.12, 0.9))
		if nod_r > 2.5:
			Palette.draw_glow_dot(_canvas, r.position + Vector2(sl_w * 0.65, sl_h * 0.38), nod_r * 0.55, Palette.CORAL)

		# 4x4 patch grid overlay on active slice
		if is_cur:
			for k in range(1, 4):
				_canvas.draw_line(Vector2(ox + sl_w * float(k) / 4.0, oy), Vector2(ox + sl_w * float(k) / 4.0, oy + sl_h), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.65), 1.1)
				_canvas.draw_line(Vector2(ox, oy + sl_h * float(k) / 4.0), Vector2(ox + sl_w, oy + sl_h * float(k) / 4.0), Color(Palette.GOLD.r, Palette.GOLD.g, Palette.GOLD.b, 0.65), 1.1)
		_canvas.draw_rect(r, Palette.GOLD if is_cur else Palette.CYAN, false, 2.2 if is_cur else 1.2)

	Palette.draw_text(_canvas, Palette.font_ui, Vector2(pad, sz.y - 18.0), "立体 Tubelet 将相邻 Z 层同一位置的图块打包成一个 3D Token，完整保留结节立体形态。", HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Palette.TEXT_MUTED)

	# Divider + Right Token Budget comparison
	_canvas.draw_line(Vector2(split_x, 12.0), Vector2(split_x, sz.y - 12.0), Palette.PANEL_BORDER, 1.2)
	var rx := split_x + 14.0
	var rw := sz.x - rx - pad
	Palette.draw_text(_canvas, Palette.font_bold, Vector2(rx, 24.0), "② 3D 体积 Token 规模对比（64×256×256）", HORIZONTAL_ALIGNMENT_LEFT, -1, 12, Palette.GOLD)

	var cr := Rect2(rx, 42.0, rw, sz.y - 60.0)
	_canvas.draw_rect(cr, Color(0.06, 0.09, 0.16, 0.92), true)
	_canvas.draw_rect(cr, Palette.PANEL_BORDER, false, 1.4)

	var row_h := (cr.size.y - 36.0) / float(TUBE_PRESETS.size())
	var cols := [Palette.EMERALD, Palette.CYAN, Palette.CORAL]
	for i in range(TUBE_PRESETS.size()):
		var tp: Dictionary = TUBE_PRESETS[i]
		var n3 := _tokens_3d(i)
		var frac := clampf(float(n3) / 17000.0, 0.10, 1.0)
		var ry := cr.position.y + 24.0 + float(i) * row_h
		var active := (i == _tube_idx)
		Palette.draw_text(_canvas, Palette.font_bold, Vector2(cr.position.x + 12, ry + 12), "%s   →   %d tokens" % [tp["name"], n3], HORIZONTAL_ALIGNMENT_LEFT, -1, 12, cols[i] if active else Palette.TEXT_MAIN)
		var bw := (rw - 24.0) * frac
		_canvas.draw_rect(Rect2(cr.position.x + 12, ry + 24, bw, 20.0), cols[i], true)
		if active:
			_canvas.draw_rect(Rect2(cr.position.x + 12, ry + 24, bw, 20.0), Color.WHITE, false, 1.6)
