using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using shadowversebydmod.Scripts.CharBosses;

namespace Sts2Headless;

// In the pinned code the read of the printed variable constructs a fresh boss
// hand card just to pass its model name and two false flags to Native().
// Preserve the original lookups and returned values without allocating a card.
internal static class PrintedVariables
{
    static Func<string,bool,bool,CardModel> _printed = null!;
    static MethodInfo _query = null!;
    static bool Stock(MethodBase? m) => m!=null && Harmony.GetPatchInfo(m) is not { Owners.Count: > 0 };
    internal static void Install(Harmony h, Assembly runtime)
    {
        if (!RunnerOptimizations.Enabled || Environment.GetEnvironmentVariable("STS2_NO_PRINTED_VARS")!=null) return;
        var item=typeof(BossCardInstance);
        var helper=item.Assembly.GetType("shadowversebydmod.Scripts.CharBosses.EnemyCardData");
        if(helper==null)return;
        var native=AccessTools.DeclaredMethod(helper,"Native",[typeof(string),typeof(bool),typeof(bool)]);
        var original=AccessTools.DeclaredMethod(helper,"Native",[item]);
        var rule=AccessTools.DeclaredMethod(helper,"Rules");
        var query=AccessTools.DeclaredMethod(helper,"Var",[item,typeof(string),typeof(int)]);
        if (!new MethodBase?[]{native,original,rule,query,item.GetConstructor(Type.EmptyTypes),
            item.GetProperty("Model")?.SetMethod,item.GetProperty("Model")?.GetMethod,
            item.GetProperty("Upgraded")?.GetMethod,item.GetProperty("SuperEvolved")?.GetMethod}.All(Stock))return;
        if(native!.ReturnType!=typeof(CardModel) || query!.ReturnType!=typeof(int))return;
        _printed=native.CreateDelegate<Func<string,bool,bool,CardModel>>();
        _query=query;
        h.Patch(rule,transpiler:new HarmonyMethod(typeof(PrintedVariables),nameof(Elide)));
    }
    static IEnumerable<CodeInstruction> Elide(IEnumerable<CodeInstruction> instructions)
    {
        var code=instructions.ToList();
        var ctor=typeof(BossCardInstance).GetConstructor(Type.EmptyTypes)!;
        int i=code.FindIndex(x=>x.opcode==OpCodes.Newobj && Equals(x.operand,ctor));
        if (i<0 || i+6>=code.Count || code[i+1].opcode!=OpCodes.Dup || code[i+2].opcode!=OpCodes.Ldarg_0 ||
            !code[i+3].Calls(typeof(BossCardInstance).GetProperty("Model")!.SetMethod!) ||
            code[i+4].opcode!=OpCodes.Ldstr || code[i+5].opcode!=OpCodes.Ldc_I4_3 || !code[i+6].Calls(_query) ||
            code.Skip(i).Take(7).Any(x=>x.labels.Count>0||x.blocks.Count>0))return code;
        code[i+6]=new CodeInstruction(OpCodes.Call,AccessTools.DeclaredMethod(typeof(PrintedVariables),nameof(Variable)));
        code.RemoveAt(i+3);
        code.RemoveRange(i,2);
        Console.Error.WriteLine("[runner] Direct printed variable reads enabled");
        return code;
    }
    static int Variable(string model,string key,int fallback) =>
        _printed(model,false,false).DynamicVars.TryGetValue(key,out var v)?(int)v.BaseValue:fallback;
}
