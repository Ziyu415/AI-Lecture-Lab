class_name HelpBadge
extends Button
## Compact circular '?' teaching badge.
## Hover shows concise floating preview; click opens full teaching explanation modal.

var help_title: String = ""
var help_summary: String = ""
var help_detail: String = ""


func _init(p_title: String = "", p_summary: String = "", p_detail: String = "") -> void:
	help_title = p_title
	help_summary = p_summary
	help_detail = p_detail
	text = "?"
	focus_mode = Control.FOCUS_NONE
	custom_minimum_size = Vector2(22, 22)
	size_flags_vertical = Control.SIZE_SHRINK_CENTER
	mouse_default_cursor_shape = Control.CURSOR_HELP


func _ready() -> void:
	var sb_n := StyleBoxFlat.new()
	sb_n.bg_color = Color(0.11, 0.18, 0.30, 0.92)
	sb_n.border_color = Color(Palette.CYAN.r, Palette.CYAN.g, Palette.CYAN.b, 0.72)
	sb_n.set_border_width_all(1)
	sb_n.set_corner_radius_all(11)
	sb_n.content_margin_left = 0
	sb_n.content_margin_right = 0
	sb_n.content_margin_top = 0
	sb_n.content_margin_bottom = 0

	var sb_h := StyleBoxFlat.new()
	sb_h.bg_color = Color(0.16, 0.32, 0.50, 1.0)
	sb_h.border_color = Palette.GOLD
	sb_h.set_border_width_all(1)
	sb_h.set_corner_radius_all(11)
	sb_h.content_margin_left = 0
	sb_h.content_margin_right = 0
	sb_h.content_margin_top = 0
	sb_h.content_margin_bottom = 0

	add_theme_stylebox_override("normal", sb_n)
	add_theme_stylebox_override("hover", sb_h)
	add_theme_stylebox_override("pressed", sb_h)
	add_theme_font_override("font", Palette.font_bold)
	add_theme_font_size_override("font_size", 12)
	add_theme_color_override("font_color", Palette.CYAN)
	add_theme_color_override("font_hover_color", Palette.GOLD)

	mouse_entered.connect(_on_hover_enter)
	mouse_exited.connect(_on_hover_exit)
	pressed.connect(_on_clicked)


func _on_hover_enter() -> void:
	HelpSystem.show_hover(help_title, help_summary, get_global_rect())


func _on_hover_exit() -> void:
	HelpSystem.hide_hover()


func _on_clicked() -> void:
	var body := help_detail if not help_detail.is_empty() else help_summary
	HelpSystem.show_modal(help_title, body)
