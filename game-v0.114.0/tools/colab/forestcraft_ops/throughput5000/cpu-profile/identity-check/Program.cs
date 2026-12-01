using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;

GameAssemblies.Register();
Checks.Run(int.Parse(args[0]),args.Length>1 && args[1]=="clear");

static class Checks
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void Run(int iterations, bool repair)
    {
        Bootstrap.Init();
        Vocab.Load();
        var asm=typeof(STS2RitsuLib.Combat.HandSize.MaxHandSizeCalculator).Assembly;
        var registry=asm.GetType("STS2RitsuLib.Models.Identity.ModModelIdentityRegistry",true)!;
        var patch=asm.GetType("STS2RitsuLib.Models.Identity.Patches.ModModelIdentityRunStateCreatePatch",true)!;
        var native=AccessTools.Method(typeof(RunState),nameof(RunState.CreateForNewRun));
        var prefix=AccessTools.Method(patch,"Prefix");
        var objectTokens=(IDictionary)AccessTools.Field(registry,"ObjectToIdentity").GetValue(null)!;
        var tokens=(IDictionary)AccessTools.Field(registry,"IdentityToObject").GetValue(null)!;
        bool HasPrefix() => Harmony.GetPatchInfo(native)?.Prefixes.Any(p=>p.PatchMethod==prefix)==true;
        Console.WriteLine(JsonSerializer.Serialize(new {kind="patch",existing=HasPrefix(),signature=native.ToString(),assembly=asm.FullName}));
        if(repair && !HasPrefix()) new Harmony("local.forest.verify.identity").Patch(native,prefix:new HarmonyMethod(prefix));
        var states=new List<WeakReference>();
        var models=new List<WeakReference>();
        for (var i=0; i<iterations; i++)
        {
            states.Add(OneRun(i,models));
            if(i==0 || (i+1)%20==0)
            {
                var bytes=GC.GetTotalMemory(true);
                int live=states.Count(x=>x.IsAlive);
                int kept=models.Count(x=>x.IsAlive);
                Console.WriteLine(JsonSerializer.Serialize(new {kind="sample",runs=i+1,registered=objectTokens.Count,reverse=tokens.Count,oldRunsAlive=live,oldModelsAlive=kept,bytes,installed=HasPrefix()}));
            }
        }
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static WeakReference OneRun(int i, List<WeakReference> models)
    {
        using var run=RunSession.Start("FORESTCRAFT",10,"IDENTITY"+i);
        var state=RunSession.State;
        models.Add(new WeakReference(state.Players[0].Deck.Cards[0]));
        return new WeakReference(state);
    }
}
