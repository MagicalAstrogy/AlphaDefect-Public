using System.Reflection;
using System.Runtime.Loader;

namespace Sts2Headless;

/// <summary>
/// 从游戏目录加载 sts2.dll 及其依赖。必须在第一次触碰任何游戏类型之前调用。
/// </summary>
public static class GameAssemblies
{
    public static string Dir { get; private set; } = "";

    public static void Register()
    {
        Dir = Environment.GetEnvironmentVariable("STS2_GAME_DIR")
              ?? AppContext.GetData("Sts2GameDir") as string
              ?? throw new InvalidOperationException("未设置游戏程序集目录");
        string[] searchDirs =
        {
            Dir,
            Path.Combine(Dir, "mods", "STS2-RitsuLib", "compat", "0.114.0"),
            Path.Combine(Dir, "mods", "STS2-RitsuLib", "shared"),
            Path.Combine(Dir, "mods", "MinionLib"),
            Path.Combine(Dir, "mods", "shadowversebydmod"),
        };
        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            foreach (string d in searchDirs)
            {
                string path = Path.Combine(d, name.Name + ".dll");
                if (File.Exists(path)) return ctx.LoadFromAssemblyPath(path);
            }
            return null;
        };
    }
}
