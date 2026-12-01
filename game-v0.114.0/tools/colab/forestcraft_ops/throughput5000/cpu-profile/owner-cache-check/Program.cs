using System.Reflection;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Models;
using STS2RitsuLib.Models.Capabilities;
using Sts2Headless;

GameAssemblies.Register();
Check.Run();
static class Check
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void Run()
    {
        Bootstrap.Init();Vocab.Load();
        using var run=RunSession.Start("FORESTCRAFT",10,"OWNER-CACHE-INTEGRATION");
        var ritsu=typeof(ModelCapabilitySet).Assembly.GetType("STS2RitsuLib.Models.Capabilities.ModelCapabilityHookListeners",true)!;
        var cache=typeof(RunSession).Assembly.GetType("Sts2Headless.OwnerCandidateFrame",true)!;
        var source=AccessTools.Method(ritsu,"GetOwnerCandidates");
        var forStep=AccessTools.Method(cache,"ForStep");
        if(Harmony.GetPatchInfo(source)?.Prefixes.Any(p=>p.PatchMethod.DeclaringType==cache)!=true)
            throw new Exception("The nominal candidate binary did not install the fast path");
        IModelCapability[] Get(AbstractModel owner)=>(IModelCapability[])source.Invoke(null,new object[]{owner})!;
        AbstractModel model=ModelDb.AllCards.Select(c=>c.ToMutable()).First(c=>Get(c).Length>=1);
        var set=ModelCapabilities.Get(model);var cap=Get(model)[0];
        IDisposable Scope(bool step)=>(IDisposable)forStep.Invoke(null,new object[]{step})!;
        using(Scope(true))
        {
            if(!Get(model).Contains(cap) || !ReferenceEquals(Get(model),Get(model)))throw new Exception("Original stable candidates changed");
            if(!set.Remove(cap) || Get(model).Contains(cap))throw new Exception("Removed capability still in active request");
            set.Add(cap);
            if(!Get(model).Contains(cap))throw new Exception("Restored capability missing in active request");
            AccessTools.Method(ritsu,"InvalidateDefaultCapabilitySourceCache").Invoke(null,null);
            if(!Get(model).Contains(cap))throw new Exception("Default cache invalidation lost the capability");
            var epoch=(long)AccessTools.Field(cache,"_changes").GetValue(null)!;
            Task.Run(()=>AccessTools.Method(ritsu,"InvalidateOwnerHookCapabilityCache").Invoke(null,new object[]{model})).GetAwaiter().GetResult();
            if((long)AccessTools.Field(cache,"_changes").GetValue(null)!<=epoch || !Get(model).Contains(cap))throw new Exception("No cross-thread invalidation");
        }
        if((bool)AccessTools.Field(cache,"_active").GetValue(null)!)throw new Exception("Retained active scope after step");
        var slots=(Array)AccessTools.Field(cache,"_slots").GetValue(null)!;
        var ownerField=slots.GetType().GetElementType()!.GetField("Owner",BindingFlags.Instance|BindingFlags.NonPublic)!;
        foreach(var slot in slots)if(ownerField.GetValue(slot)!=null)throw new Exception("Slot holds model beyond step");
        using(Scope(false))if(!Get(model).Contains(cap))throw new Exception("Uncached protocol entry changed candidates");
        Console.WriteLine($"Checked add/remove in the same step, default and cross-thread invalidation, reference release, and fallback for {model.Id}.");
    }
}
