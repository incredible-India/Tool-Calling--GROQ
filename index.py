import json
import os
from groq import Groq

def getEmployeeList():
    return {
        "Employee1" : "Himanshu",
        "Employee2" : "Sachin",
        "Employee3" : "Rahul",
        "Employee4" : "Rohit",
        "Employee5" : "Virat"
    }

def getEmployeeEmail(employeeName):
    return employeeName + "@gmail.com"

def getEmployeeDetails(employeeName):
    return {
        "name" : employeeName,
        "email" : getEmployeeEmail(employeeName)
    }

tool = [
    {
    "type":"function",
    "function":{
        "name":"getEmployeeList",
        "description":"Returns a list of employees",
        "parameters":{
            "type":"object",
            "properties":{}
        },       
    }},
    {
        "type":"function",
        "function":{
            "name":"getEmployeeEmail",
            "description":"Returns the email of the employee",
            "parameters":{
                "type":"object",
                "properties":{
                    "employeeName":{
                        "type":"string",
                        "description":"The name of the employee"
                    }
                },
                "required":["employeeName"] 
            }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"getEmployeeDetails",
            "description":"Returns the details of the employee",
            "parameters":{
                "type":"object",
                "properties":{
                    "employeeName":{
                        "type":"string",
                        "description":"The name of the employee"
                    }
                },
                "required":["employeeName"] 
            }
        }
    }
]


messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant responsible for returning employee information. "
            "Always verify whether the requested employee exists before responding. "
            "If the employee exists, return the available details accurately. "
            "If the employee does not exist, clearly state that the employee was not found. "
            "Do not assume or fabricate employee data."
        )
    }
]


client = Groq(
    api_key="Api key"
)
Functions = {
    "getEmployeeList" : getEmployeeList,
    "getEmployeeEmail" : getEmployeeEmail,
    "getEmployeeDetails" : getEmployeeDetails
}
while True:
    print("ask me anything..")
    user = input()

    # Append user message
    messages.append({
        "role": "user",
        "content": user
    })

    # First model call
    chat_response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=tool,
        tool_choice="auto"
    )
    chat_message = chat_response.choices[0].message

    # Execute tool calls if any
    if chat_message.tool_calls:
        for tool_call in chat_message.tool_calls:
            func_name = tool_call.function.name
            raw_args = tool_call.function.arguments
            args = json.loads(raw_args) if raw_args else {}
            args = args or {}

            # Execute function
            result = Functions[func_name](**args)

            # Append tool result
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(result)
            })

        # After all tools executed, call model again for final assistant response
        chat_response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages
        )
        chat_message = chat_response.choices[0].message

    # Append final assistant message
    messages.append({
        "role": "assistant",
        "content": chat_message.content
    })

    # Print assistant response
    print(chat_message.content)



                
            
