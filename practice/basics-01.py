# age = int(input("Enter your age "))

# if age >= 100:
#     print("bitch you dead")
# elif age >= 18 :
#     print("You are now signed up")
# elif age < 0 :
#     print(" You have not been born yet")
# else: 
#     print("You must be 18+ to sign up")
    

# response = input("Would you like some food? (Y/N): ")

# if response == "Y":
#     print("Have some food")
# else:
#     print("No food for you")
    
    
# name = input("Enter your name: ")

# if name == "":
#     print("You did not type your name!")
# else: 
#     print(f"Hello {name}")

# for_sale = False

# if for_sale:
#     print("this item is for sale")
# else:
#     print("this item is not for sale")

# successful = True

# for number in range(3):
#     print("Attempt ", number +1)
#     if successful: 
#         print("successful")
#         break
# else:
#     print("attempted 3 times and failed")

# for x in range(5):
#     for y in range (3):
#         print(f"({x + 1}, {y + 1})")
        
from pathlib import Path
import json

path = Path(__file__).parent / 'characters.json'

characters = {
    "characters": [
        {"name": "Mario", "age": 25},
        {"name": "Luigi", "age": 27},
        {"name": "Peach", "age": 26},
        {"name": "Browser", "age": 35},
    ]
}

def write_json():
    with path.open('w') as file:
        json.dump(characters, file, indent=2)
    return

def read_json():
    with path.open('r') as file:
        print()
    return

def main():
    write_json()
    data = read_json()
    print(data)
    
if __name__ == "__main__":
    main()