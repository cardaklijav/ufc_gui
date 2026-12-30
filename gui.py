import tkinter as tk
import customtkinter as ctk
from predictor import UfcPredictor, WEIGHT_CLASSES

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

predictor = UfcPredictor()
fighter_names = predictor.fighter_names()


class AutocompleteEntry(ctk.CTkFrame):

    def __init__(self, master, options, on_select=None, placeholder="", **kwargs):
        super().__init__(master, fg_color="transparent")
        self.options = options
        self.on_select = on_select

        self.var = tk.StringVar()
        self.entry = ctk.CTkEntry(self, textvariable=self.var, placeholder_text=placeholder, **kwargs)
        self.entry.pack(fill="x")

        self.popup = None
        self.listbox = None

        self.var.trace_add("write", self._on_change)
        self.entry.bind("<FocusOut>", self._on_focus_out)
        self.entry.bind("<Down>", self._focus_listbox)
        self.entry.bind("<Return>", self._select_first)

    def get(self):
        return self.var.get()

    def set(self, value):
        self.var.set(value)

    def _on_change(self, *args):
        text = self.var.get().strip().lower()
        if not text:
            self._hide_popup()
            return
        matches = [o for o in self.options if text in o.lower()][:50]
        if not matches:
            self._hide_popup()
            return
        self._show_popup(matches)

    def _show_popup(self, matches):
        if self.popup is None:
            self.popup = tk.Toplevel(self)
            self.popup.wm_overrideredirect(True)
            self.popup.attributes("-topmost", True)

            container = tk.Frame(self.popup, bg="#2b2b2b")
            container.pack(fill="both", expand=True)

            scrollbar = tk.Scrollbar(container)
            scrollbar.pack(side="right", fill="y")

            self.listbox = tk.Listbox(
                container, bg="#2b2b2b", fg="white",
                selectbackground="#1f6aa5", highlightthickness=0,
                bd=0, activestyle="none", font=("Segoe UI", 12),
                yscrollcommand=scrollbar.set
            )
            self.listbox.pack(side="left", fill="both", expand=True)
            scrollbar.config(command=self.listbox.yview)

            self.listbox.bind("<<ListboxSelect>>", self._on_listbox_select)
            self.listbox.bind("<Return>", self._on_listbox_select)
            self.listbox.bind("<MouseWheel>", self._on_mousewheel)
            self.listbox.bind("<Button-4>", self._on_mousewheel)
            self.listbox.bind("<Button-5>", self._on_mousewheel)

        self.listbox.delete(0, "end")
        for m in matches:
            self.listbox.insert("end", m)

        x = self.entry.winfo_rootx()
        y = self.entry.winfo_rooty() + self.entry.winfo_height()
        width = self.entry.winfo_width()
        height = min(len(matches), 8) * 22
        self.popup.geometry(f"{width}x{height}+{x}+{y}")
        self.popup.deiconify()

    def _on_mousewheel(self, event):
        if event.num == 4:
            self.listbox.yview_scroll(-1, "units")
        elif event.num == 5:
            self.listbox.yview_scroll(1, "units")
        else:
            self.listbox.yview_scroll(-1 if event.delta > 0 else 1, "units")

    def _hide_popup(self):
        if self.popup is not None:
            self.popup.withdraw()

    def _on_listbox_select(self, event):
        if not self.listbox.curselection():
            return
        value = self.listbox.get(self.listbox.curselection()[0])
        self.var.set(value)
        self._hide_popup()
        self.entry.focus_set()
        if self.on_select:
            self.on_select(value)

    def _select_first(self, event):
        # a hidden list still holds the suggestions of an earlier text
        if self.popup and self.popup.state() != "withdrawn" and self.listbox.size() > 0:
            value = self.listbox.get(0)
            self.var.set(value)
            self._hide_popup()
            if self.on_select:
                self.on_select(value)

    def _focus_listbox(self, event):
        if self.popup and self.popup.state() != "withdrawn":
            self.listbox.focus_set()
            self.listbox.selection_set(0)

    def _on_focus_out(self, event):
        self.after(150, self._hide_popup)


app = ctk.CTk()
app.title("UFC Predictor")
app.geometry("600x580")

frame_fighters = ctk.CTkFrame(app, fg_color="transparent")
frame_fighters.pack(fill="x", padx=20, pady=(20, 10))
frame_fighters.grid_columnconfigure((0, 1), weight=1)

label1 = ctk.CTkLabel(frame_fighters, text="Fighter 1")
label1.grid(row=0, column=0, sticky="w", padx=(0, 5))

label2 = ctk.CTkLabel(frame_fighters, text="Fighter 2")
label2.grid(row=0, column=1, sticky="w", padx=(5, 0))


def update_weight_class(name):
    fighter = predictor.get_fighter(name)
    if fighter and fighter.get("weight_class"):
        combo_weight.set(fighter["weight_class"])


entry1 = AutocompleteEntry(frame_fighters, fighter_names, on_select=update_weight_class,
                            placeholder="Type a fighter's name...")
entry1.grid(row=1, column=0, sticky="ew", padx=(0, 5))
entry1.set("Jon Jones" if "Jon Jones" in fighter_names else "")

entry2 = AutocompleteEntry(frame_fighters, fighter_names, on_select=update_weight_class,
                            placeholder="Type a fighter's name...")
entry2.grid(row=1, column=1, sticky="ew", padx=(5, 0))
entry2.set("Tom Aspinall" if "Tom Aspinall" in fighter_names else "")

frame_settings = ctk.CTkFrame(app, fg_color="transparent")
frame_settings.pack(fill="x", padx=20, pady=10)

combo_weight = ctk.CTkComboBox(frame_settings, values=WEIGHT_CLASSES, width=170, state="readonly")
combo_weight.set("Heavyweight")
combo_weight.pack(side="left")

rounds_var = ctk.IntVar(value=3)
radio3 = ctk.CTkRadioButton(frame_settings, text="3 rounds", variable=rounds_var, value=3)
radio5 = ctk.CTkRadioButton(frame_settings, text="5 rounds", variable=rounds_var, value=5)


def on_title_toggle():
    if title_var.get():
        rounds_var.set(5)
        radio3.configure(state="disabled")
    else:
        radio3.configure(state="normal")


title_var = ctk.BooleanVar(value=False)
check_title = ctk.CTkCheckBox(frame_settings, text="Title fight", variable=title_var,
                               command=on_title_toggle)
check_title.pack(side="left", padx=15)
radio3.pack(side="left", padx=5)
radio5.pack(side="left", padx=5)

btn_predict = ctk.CTkButton(app, text="Predict winner")
btn_predict.pack(pady=15)

frame_result = ctk.CTkFrame(app)
frame_result.pack(fill="both", expand=True, padx=20, pady=(0, 20))

result_title = ctk.CTkLabel(frame_result, text="The result will appear here",
                             text_color="gray", font=ctk.CTkFont(size=15, weight="bold"))
result_title.pack(pady=(15, 10))

warning_label = ctk.CTkLabel(frame_result, text="", text_color="#e0a030",
                              font=ctk.CTkFont(size=12), wraplength=400)
warning_label.pack(pady=(0, 5))

bar1_label = ctk.CTkLabel(frame_result, text="")
bar1_label.pack(anchor="w", padx=15)
bar1 = ctk.CTkProgressBar(frame_result)
bar1.set(0)
bar1.pack(fill="x", padx=15, pady=(0, 8))

bar2_label = ctk.CTkLabel(frame_result, text="")
bar2_label.pack(anchor="w", padx=15)
bar2 = ctk.CTkProgressBar(frame_result)
bar2.set(0)
bar2.pack(fill="x", padx=15, pady=(0, 10))

reasons_label = ctk.CTkLabel(frame_result, text="", justify="left", anchor="w", wraplength=400)
reasons_label.pack(fill="x", padx=15, pady=(0, 15))


def show_error(message):
    """Shows the message and clears the previous result, so that it cannot be
    mistaken for the current selection."""
    result_title.configure(text=message, text_color="red")
    for label in (warning_label, bar1_label, bar2_label, reasons_label):
        label.configure(text="")
    bar1.set(0)
    bar2.set(0)


def on_predict():
    name1 = entry1.get()
    name2 = entry2.get()

    if name1 not in fighter_names or name2 not in fighter_names:
        show_error("Pick fighters from the list (click a suggestion).")
        return
    if name1 == name2:
        show_error("Pick two different fighters.")
        return

    result = predictor.predict(
        name1, name2,
        weight_class=combo_weight.get(),
        title_bout=title_var.get(),
        no_of_rounds=rounds_var.get(),
    )

    if result["cross_weight_class"]:
        warning_label.configure(
            text=f"⚠ Cross-division matchup: {result['fighter1_natural_class']} vs "
                 f"{result['fighter2_natural_class']}"
        )
    else:
        warning_label.configure(text="")

    favored = name1 if result["p1"] >= result["p2"] else name2
    result_title.configure(text=f"Favorite: {favored}", text_color="white")

    bar1_label.configure(text=f"{name1} — {result['p1']*100:.1f}%")
    bar1.set(result["p1"])

    bar2_label.configure(text=f"{name2} — {result['p2']*100:.1f}%")
    bar2.set(result["p2"])

    reasons_text = "\n".join(f"• {r}" for r in result["reasons"])
    reasons_label.configure(text=reasons_text)


btn_predict.configure(command=on_predict)

if __name__ == "__main__":
    app.mainloop()
