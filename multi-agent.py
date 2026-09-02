# 伪代码
class State(typeddict):
    question:str
    assignment:dict
    answer:dict
    final_answer:str

# multi-agent:superviser-subagent-report
async def run_agent(name,instruction):
    result = llm(
        f"""
        你是一个{name}Agent
        你需要完成{instruction}任务
        """
    )
    return {
        name:result
    }
async def supervisor(state:State):
    assignment = llm(
        f"""
        你是一个suporvisor Agent
        请根据用户问题，选择多个执行Agent并分配任务
        请返回Json格式输出，例子：
        {{
            "read":"读代码",
            "write":"写代码"
        }}
        问题：{state["question"]}
        """
    )
    assignments = parse_json(assignment)
    state["assignment"] = assignments

    #并行执行多个sub agent
    task = [run_agent(name,instruction) for name,instruction in assignments.items()]

    updates = await asyncio.gather(*task)
    for update in updates:
        state["answer"].update(update)

    state["final_answer"] = llm(
        f"""
        请根据多个Agent的回答，总结答案并汇总回复
        用户问题：{state["question"]}
        Agent结果：{state["answer"]}
        """
    )

    return state