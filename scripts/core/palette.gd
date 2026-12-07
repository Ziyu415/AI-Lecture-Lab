extends Node
## Unified 3Blue1Brown-inspired visual palette, CJK+Math fonts, UI styling,
## and crisp procedural glow drawing helpers.

# Core dark canvas colors (projector-friendly high contrast)
const BG_DEEP := Color("#0B0F19")
const PANEL_BG := Color(0.071, 0.094, 0.149, 0.90)
const PANEL_ALT := Color(0.095, 0.125, 0.195, 0.94)
const PANEL_BORDER := Color(0.20, 0.28, 0.42, 0.85)
const GRID_DIM := Color(0.22, 0.31, 0.46, 0.30)
const AXIS_COLOR := Color(0.55, 0.66, 0.82, 0.75)

# Semantic accent colors (consistent across all Acts & Labs)
const CYAN := Color("#38BDF8")       # Data / Forward pass / Positive weight / Train
const GOLD := Color("#FBBF24")       # Gradient / Learning rate / Highlight / Backprop
const CORAL := Color("#FB7185")      # Loss / Error / Negative weight / Test
const EMERALD := Color("#34D399")    # Converged / Ground truth / Regularized / Target
const VIOLET := Color("#A78BFA")     # Hidden layer / Nonlinearity / Model curve
const SKY_LIGHT := Color("#BAE6FD")
const TEXT_MAIN := Color("#F1F5F9")
const TEXT_MUTED := Color("#94A3B8")
const TEXT_DIM := Color("#64748B")

# Hex strings for BBCode formula dock & help cards
const HEX_CYAN := "#38BDF8"
const HEX_GOLD := "#FBBF24"
const HEX_CORAL := "#FB7185"
const HEX_EMERALD := "#34D399"
const HEX_VIOLET := "#A78BFA"
const HEX_TEXT := "#F1F5F9"
const HEX_MUTED := "#94A3B8"

var font_ui: SystemFont
var font_bold: SystemFont
var font_math: SystemFont
var app_theme: Theme
var font_scale: float = 1.0

signal font_scale_changed(new_scale: float)


func _ready() -> void:
	_init_fonts()
	_init_theme()


func _init_fonts() -> void:
	font_ui = SystemFont.new()
	font_ui.font_names = PackedStringArray([
		"Microsoft YaHei UI",
		"Microsoft YaHei",
		"Segoe UI",
		"Cambria Math",
		"SimHei"
	])
	font_ui.subpixel_positioning = TextServer.SUBPIXEL_POSITIONING_AUTO
	font_ui.oversampling = 2.0

	font_bold = SystemFont.new()
	font_bold.font_names = PackedStringArray([
		"Microsoft YaHei UI",
		"Microsoft YaHei",
		"Segoe UI",
		"Cambria Math"
	])
	font_bold.font_weight = 700
	font_bold.subpixel_positioning = TextServer.SUBPIXEL_POSITIONING_AUTO
	font_bold.oversampling = 2.0

	font_math = SystemFont.new()
	font_math.font_names = PackedStringArray([
		"Cambria Math",
		"Cascadia Mono",
		"Consolas",
		"Microsoft YaHei UI"
	])
	font_math.subpixel_positioning = TextServer.SUBPIXEL_POSITIONING_AUTO
	font_math.oversampling = 2.0


func _init_theme() -> void:
	app_theme = Theme.new()
	app_theme.default_font = font_ui
	app_theme.default_font_size = 14

	var panel_sb := make_panel_style(PANEL_BG, PANEL_BORDER, 10, 1)
	app_theme.set_stylebox("panel", "PanelContainer", panel_sb)

	var btn_normal := make_panel_style(Color(0.11, 0.15, 0.24, 0.95), Color(0.24, 0.34, 0.52, 0.9), 8, 1)
	btn_normal.content_margin_left = 10
	btn_normal.content_margin_right = 10
	btn_normal.content_margin_top = 6
	btn_normal.content_margin_bottom = 6

	var btn_hover := make_panel_style(Color(0.15, 0.22, 0.35, 0.98), CYAN, 8, 1)
	btn_hover.content_margin_left = 10
	btn_hover.content_margin_right = 10
	btn_hover.content_margin_top = 6
	btn_hover.content_margin_bottom = 6

	var btn_pressed := make_panel_style(Color(0.10, 0.28, 0.42, 1.0), CYAN, 8, 2)
	btn_pressed.content_margin_left = 10
	btn_pressed.content_margin_right = 10
	btn_pressed.content_margin_top = 6
	btn_pressed.content_margin_bottom = 6

	app_theme.set_stylebox("normal", "Button", btn_normal)
	app_theme.set_stylebox("hover", "Button", btn_hover)
	app_theme.set_stylebox("pressed", "Button", btn_pressed)
	app_theme.set_stylebox("focus", "Button", btn_hover)
	app_theme.set_color("font_color", "Button", TEXT_MAIN)
	app_theme.set_color("font_hover_color", "Button", Color.WHITE)
	app_theme.set_color("font_pressed_color", "Button", SKY_LIGHT)

	app_theme.set_color("font_color", "Label", TEXT_MAIN)
	app_theme.set_color("font_color", "CheckButton", TEXT_MAIN)
	app_theme.set_color("font_color", "CheckBox", TEXT_MAIN)
	app_theme.set_color("default_color", "RichTextLabel", TEXT_MAIN)

	var slider_bg := StyleBoxFlat.new()
	slider_bg.bg_color = Color(0.16, 0.22, 0.34, 1.0)
	slider_bg.set_corner_radius_all(4)
	slider_bg.content_margin_top = 4
	slider_bg.content_margin_bottom = 4

	var slider_fill := StyleBoxFlat.new()
	slider_fill.bg_color = CYAN
	slider_fill.set_corner_radius_all(4)
	slider_fill.content_margin_top = 4
	slider_fill.content_margin_bottom = 4

	app_theme.set_stylebox("slider", "HSlider", slider_bg)
	app_theme.set_stylebox("grabber_area", "HSlider", slider_fill)
	app_theme.set_stylebox("grabber_area_highlight", "HSlider", slider_fill)


func make_panel_style(bg: Color, border: Color, radius: int = 10, border_w: int = 1) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = bg
	sb.border_color = border
	sb.set_border_width_all(border_w)
	sb.set_corner_radius_all(radius)
	sb.content_margin_left = 12
	sb.content_margin_right = 12
	sb.content_margin_top = 10
	sb.content_margin_bottom = 10
	return sb


func set_font_scale(scale_val: float) -> void:
	font_scale = clampf(scale_val, 0.85, 1.35)
	app_theme.default_font_size = int(round(14.0 * font_scale))
	font_scale_changed.emit(font_scale)


func draw_text(canvas: CanvasItem, font: Font, pos: Vector2, text_str: String, alignment: HorizontalAlignment = HORIZONTAL_ALIGNMENT_LEFT, width: float = -1.0, font_size: int = 16, modulate: Color = Color.WHITE) -> void:
	canvas.draw_string(font, pos, I18n.tr_text(text_str), alignment, width, font_size, modulate)


func draw_glow_line(canvas: CanvasItem, from: Vector2, to: Vector2, col: Color, width: float = 2.5, glow_alpha: float = 0.26) -> void:
	var g1 := Color(col.r, col.g, col.b, col.a * glow_alpha * 0.45)
	var g2 := Color(col.r, col.g, col.b, col.a * glow_alpha)
	canvas.draw_line(from, to, g1, width * 3.8, true)
	canvas.draw_line(from, to, g2, width * 2.1, true)
	canvas.draw_line(from, to, col, width, true)


func draw_glow_polyline(canvas: CanvasItem, points: PackedVector2Array, col: Color, width: float = 3.0, glow_alpha: float = 0.28) -> void:
	if points.size() < 2:
		return
	var g1 := Color(col.r, col.g, col.b, col.a * glow_alpha * 0.4)
	var g2 := Color(col.r, col.g, col.b, col.a * glow_alpha)
	canvas.draw_polyline(points, g1, width * 3.6, true)
	canvas.draw_polyline(points, g2, width * 2.0, true)
	canvas.draw_polyline(points, col, width, true)


func draw_glow_dot(canvas: CanvasItem, pos: Vector2, radius: float, col: Color, ring_col: Color = Color.WHITE) -> void:
	canvas.draw_circle(pos, radius * 2.4, Color(col.r, col.g, col.b, col.a * 0.12))
	canvas.draw_circle(pos, radius * 1.6, Color(col.r, col.g, col.b, col.a * 0.26))
	canvas.draw_circle(pos, radius, col)
	if ring_col.a > 0.01:
		canvas.draw_arc(pos, radius, 0.0, TAU, 24, Color(ring_col.r, ring_col.g, ring_col.b, 0.78), 1.5, true)


func draw_glow_arrow(canvas: CanvasItem, from: Vector2, to: Vector2, col: Color, width: float = 2.6, head_len: float = 11.0) -> void:
	var dir := to - from
	var length := dir.length()
	if length < 2.0:
		return
	var u := dir / length
	var perp := Vector2(-u.y, u.x)
	draw_glow_line(canvas, from, to, col, width)
	var p1 := to - u * head_len + perp * (head_len * 0.48)
	var p2 := to - u * head_len - perp * (head_len * 0.48)
	var tri := PackedVector2Array([to, p1, p2])
	canvas.draw_colored_polygon(tri, col)


func make_section_label(text_str: String, accent: Color = CYAN) -> Label:
	var lbl := Label.new()
	lbl.text = text_str
	lbl.add_theme_font_override("font", font_bold)
	lbl.add_theme_font_size_override("font_size", 14)
	lbl.add_theme_color_override("font_color", accent)
	return lbl


## Section title row paired with a '?' teaching badge
func make_section_header(text_str: String, accent: Color, help_title: String, help_summary: String, help_detail: String = "") -> HBoxContainer:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	var lbl := make_section_label(text_str, accent)
	lbl.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(lbl)
	row.add_child(HelpBadge.new(help_title, help_summary, help_detail))
	return row


## Compact row with label + optional '?' badge + live value label
func make_param_header(label_text: String, val_color: Color, help_title: String = "", help_summary: String = "", help_detail: String = "") -> Dictionary:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	var lbl := Label.new()
	lbl.text = label_text
	lbl.add_theme_font_size_override("font_size", 13)
	row.add_child(lbl)
	if not help_title.is_empty():
		row.add_child(HelpBadge.new(help_title, help_summary, help_detail))
	var spacer := Control.new()
	spacer.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(spacer)
	var val_lbl := Label.new()
	val_lbl.add_theme_font_override("font", font_math)
	val_lbl.add_theme_font_size_override("font_size", 13)
	val_lbl.add_theme_color_override("font_color", val_color)
	row.add_child(val_lbl)
	return {"row": row, "value_label": val_lbl}


## Safe OptionButton that never expands sidebar width beyond its container
func make_option_button() -> OptionButton:
	var opt := OptionButton.new()
	opt.fit_to_longest_item = false
	opt.clip_text = true
	opt.focus_mode = Control.FOCUS_NONE
	opt.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return opt


## Toggle row paired cleanly with a '?' teaching badge
func make_toggle_with_help(text_str: String, pressed_init: bool, help_title: String, help_summary: String, help_detail: String = "") -> Dictionary:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 6)
	var chk := CheckButton.new()
	chk.text = text_str
	chk.button_pressed = pressed_init
	chk.focus_mode = Control.FOCUS_NONE
	chk.clip_text = true
	chk.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	row.add_child(chk)
	row.add_child(HelpBadge.new(help_title, help_summary, help_detail))
	return {"row": row, "check": chk}


func make_hint_label(text_str: String) -> Label:
	var lbl := Label.new()
	lbl.text = text_str
	lbl.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	lbl.add_theme_font_size_override("font_size", 12)
	lbl.add_theme_color_override("font_color", TEXT_MUTED)
	return lbl
