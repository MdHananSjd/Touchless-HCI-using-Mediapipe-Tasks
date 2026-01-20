import pyautogui

pyautogui.FAILSAFE = False

class MouseController:
    def move(self, x, y):
        pyautogui.moveTo(x, y)

    def click(self):
        pyautogui.click()
