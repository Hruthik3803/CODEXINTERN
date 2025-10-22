import pyttsx3
import speech_recognition as sr
from utils import commands  
import datetime
import time

engine = pyttsx3.init()

def speak(text):
    """Print and speak the text."""
    print(text)
    engine.say(text)
    engine.runAndWait()

def listen():
    """Listen for voice input and return it as a lowercase string."""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        recognizer.pause_threshold = 1
        audio = recognizer.listen(source)
    try:
        command = recognizer.recognize_google(audio)
        command = command.lower()
        print(f"[DEBUG] Recognized command: '{command}'")
        return command
    except sr.UnknownValueError:
        print("[DEBUG] Could not understand audio")
        return ""
    except sr.RequestError:
        print("[DEBUG] Speech service unavailable")
        return ""

def run_assistant():
    """Main loop for the assistant."""
    speak("Hello! I am your personal assistant. How can I help you?")

    while True:
        command = listen()
        if not command:
            continue

        response = ""

        # Time
        if "time" in command:
            response = f"The time is {datetime.datetime.now().strftime('%H:%M')}"

        elif "date" in command:
            response = f"Today's date is {datetime.datetime.now().strftime('%Y-%m-%d')}"

        elif "hello" in command or "hi" in command:
            response = "Hello! How can I help you today?"

        elif "weather" in command:
            speak("Which city?")
            city = listen()
            if city:
                response = commands.get_weather(city)
            else:
                response = "Sorry, I did not get the city name."

        elif "wikipedia" in command:
            speak("What should I search on Wikipedia?")
            query = listen()
            if query:
                response = commands.search_wikipedia(query)
            else:
                response = "Sorry, I did not get the topic."

        elif "joke" in command:
            response = commands.tell_joke()

        elif "play" in command:
            video = command.replace("play", "").strip()
            if video:
                response = commands.play_youtube(video)
            else:
                response = "Please specify the video name."

        elif "exit" in command or "quit" in command:
            response = "Goodbye!"
            speak(response)
            break

        else:
            response = "I am not sure how to help with that."

        speak(response)
        time.sleep(0.5)  

if __name__ == "__main__":
    run_assistant()
