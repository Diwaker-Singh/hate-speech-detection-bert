import tkinter as tk
from tkinter import *

import predict

win = Tk()
win.geometry("750x500")

def display_text():
    global entry
    string = entry.get()
    label.configure(text="Processing...")
    if predict.is_hate(string):
        label.configure(text="This sentence is hateful")
        label.config(fg="red")
    else:
        label.configure(text="This sentence is not hateful")
        label.config(fg="green")

heading = Label(win, text="Hate Speech Detection by DADS\n\n", font=("Courier 26 bold"))
heading.pack()

inp = Label(win, text="Enter Sentence", font=("Times New Roman 15"))
inp.pack()
entry = Entry(win, width=25, font=("Courier 20"))
entry.focus_set()
entry.pack()

b = tk.Button(
    win, text="Classify", font=("Courier 14 bold"),
    width=20, command=display_text
).pack(pady=50)

label = tk.Label(win, text="", font=("Times New Roman 22 bold italic"))
label.pack()
win.title('Hate Speech Detector')
win.mainloop()
