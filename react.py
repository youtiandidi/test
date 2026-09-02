def react_agent(question,tools,max_steps):
    for _ in range(max_steps):
        response =  llm(
            f'''
            问题：{question}
            历史记录：{history}
            
            请返回：
            Thought:思考过程
            Action：工具名
            Action_input：工具参数
            
            如果可以返回最终答案，请返回：final_answer：答案
            '''
        )

        if fianl_answer in response:
            return response.split("final_answer:")[1].strip()

        action = parse_action(response)
        action_input = parse_action_input(response)

        observation = tools[action][action_input]

        history.append(
            "Thought":response,
            "Action":action,
            "Observation":observation
        )
    return "我无法回答这个问题"