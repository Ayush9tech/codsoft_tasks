import random
import wikipedia
import re
def usable_input(user_input):
    text=user_input.lower().strip()   
    if re.search(r"\b(hi|hello|hey|greetings|good morning|good afternoon|good evening)\b",text):
        return random.choice([
            "Hello! How can I help you today?",
            "Hi there! What's on your mind?",
            "Hey! Nice to see you."
        ])
    elif re.search(r"\bwho are you|your name\b",text):
        return random.choice([
            "I am a friendly chatbot here to assist you.",
            "You can call me ChatBot. How can I help?",
            "I'm your virtual assistant. What do you need?"
        ])
    elif re.search(r"\bhow are you\b",text):
        return random.choice([
            "I'm just a program, but I'm functioning well! How about you?",
            "I'm doing great! Thanks for asking. How are you?",
            "I'm here to help you. How can I assist you today?"
        ])
    elif re.search(r"\bwhat can you do\b",text):
        return random.choice([
            "I can answer your questions, provide information, and assist with various tasks.",
            "I can chat with you, help you find information, and more!",
            "I can help you with a variety of topics. Just ask!"
        ])
    elif re.search(r"\bthank you|thanks\b",text):
        return random.choice([
            "You're welcome! Happy to help.",
            "No problem! If you have more questions, feel free to ask.",
            "Anytime! Let me know if there's anything else I can do for you."
        ])
    elif re.search(r"\bweather\b", text):
        return "I can't check live weather, but I hope it's nice outside!"
 
    elif re.search(r"\btime\b", text):
        import datetime
        now = datetime.datetime.now().strftime("%H:%M:%S")
        return f"The current system time is {now}."
 
    elif re.search(r"\bjoke\b", text):
        return random.choice([
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why did the function break up with the variable? It felt used.",
            "I would tell you a UDP joke, but you might not get it."
        ])
    elif re.search(r"\b(bye|goodbye|see you later)\b", text):
        return random.choice([
            "Goodbye! Have a great day.",
            "See you later! Take care.",
            "Bye! Come back anytime."
        ])
    elif re.search(r"\b(detail|more information|explain)\b", text):
        result=wikipedia.summary(user_input, sentences=3, auto_suggest=False)
        return result
    else:
        try:
            result = wikipedia.summary(user_input, sentences=1, auto_suggest=False)
            return result
        except wikipedia.exceptions.DisambiguationError:
            return "That's a bit ambiguous. Could you be more specific?"
        except wikipedia.exceptions.PageError:
            return "I'm sorry, I couldn't find any information on that topic."
        except Exception as e:
            return "Something went wrong while searching."
def chat():
    print("Chatbot: Hello! I'm a simple chatbot. Type 'quit' to exit.")
    while True:
        user_input = input("You: ")
        if not user_input.strip():
            continue
        response = usable_input(user_input)
        print(f"Chatbot: {response}")
        if re.search(r"\bbye|goodbye|see you later\b", user_input.lower()):
            break
if __name__ == "__main__":
    chat()