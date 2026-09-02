async def weather_tool(params):
    city = params["city"]
    weather_data = {
        "北京":"35"
    }
    if city in weather_data:
        return weather_data[city]
    raise Exception("工具调用异常")

async def fall_weather_tool(params):
    return ""

async def call_tool(tool,params,fallback=None,max_retries = 3):
    for attempt in range(max_retries):
        try:
            return await tool(params)
        except Exception as e:
            print(f"调用工具失败{attempt+1}次：{e}")

    if fallback is not None:
        return await fallback(params)

    return "工具调用失败"

async def main():
    result = await call_tool(
        weather_tool,
        params = {"city":"北京"},
        fallback = fall_weather_tool
    )
    print(result)