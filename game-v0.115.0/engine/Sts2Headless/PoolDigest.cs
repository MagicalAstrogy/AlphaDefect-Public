using System.Reflection;
using HarmonyLib;
using shadowversebydmod.Scripts.CardArchetypes;
using Data=shadowversebydmod.Scripts.CardArchetypes.CardArchetypePlayerRunData;

namespace Sts2Headless;

// Only memoize the computed string for one immutable copy of the exact
// inputs. Validation, fallback logic and error reporting always run.
internal static class PoolDigest
{
    sealed record Snapshot(string Character,int Mode,bool Nostalgia,bool All,
        string[] Chosen,string[] Active,string[] Available,string[] Random,string Digest);
    [ThreadStatic] static Snapshot? _last;
    internal static void Install(Harmony h, Assembly runtime)
    {
        if (!RunnerOptimizations.Enabled || Environment.GetEnvironmentVariable("STS2_NO_POOL_DIGEST")!=null) return;
        var q=AccessTools.DeclaredMethod(typeof(CardArchetypeSelection),"ComputeResolvedPoolChecksum",[typeof(Data)]);
        if(q is not {IsStatic:true}||q.ReturnType!=typeof(string)||Harmony.GetPatchInfo(q) is { Owners.Count: > 0 } ||
            typeof(Data).GetProperties().Any(p=>p.GetMethod is { } m && Harmony.GetPatchInfo(m) is { Owners.Count: >0 }))return;
        h.Patch(q,prefix:new HarmonyMethod(typeof(PoolDigest),nameof(Lookup)),postfix:new HarmonyMethod(typeof(PoolDigest),nameof(Record)));
        Console.Error.WriteLine("[runner] Repeated card-pool digest enabled");
    }
    static bool Bounded(List<string>? items) => items is {Count: <=512} && items.GetType()==typeof(List<string>);
    static bool Same(List<string> src,string[] old)
    {
        if(src.Count!=old.Length)return false;
        for(int i=0;i<old.Length;i++) if(src[i]!=old[i])return false;
        return true;
    }
    static bool Lookup(Data __0,ref string __result,out bool __state)
    {
        __state=false;
        if(__0==null || (uint)__0.ActivationMode>1 || __0.CharacterId is not {Length: <=160} ||
           !Bounded(__0.SelectedArchetypeIds) || !Bounded(__0.ResolvedActiveArchetypeIds) ||
           !Bounded(__0.ResolvedAvailableCardIds) || !Bounded(__0.ResolvedRandomPoolCardIds))return true;
        if(_last is {} old && old.Character==__0.CharacterId && old.Mode==(int)__0.ActivationMode &&
           old.Nostalgia==__0.NostalgicCardsEnabled && old.All==__0.FullCardPoolEnabled &&
           Same(__0.SelectedArchetypeIds,old.Chosen) && Same(__0.ResolvedActiveArchetypeIds,old.Active) &&
           Same(__0.ResolvedAvailableCardIds,old.Available) && Same(__0.ResolvedRandomPoolCardIds,old.Random))
        {
            __result=old.Digest;return false;
        }
        __state=true;
        return true;
    }
    static bool Short(List<string> v) => v.TrueForAll(static k=>k is { Length: <=160 });
    static void Record(Data __0,string __result,bool __state)
    {
        if(!__state || __result is not {Length:64} || !Short(__0.SelectedArchetypeIds) || !Short(__0.ResolvedActiveArchetypeIds) ||
           !Short(__0.ResolvedAvailableCardIds) || !Short(__0.ResolvedRandomPoolCardIds))return;
        _last=new(__0.CharacterId,(int)__0.ActivationMode,__0.NostalgicCardsEnabled,__0.FullCardPoolEnabled,
            __0.SelectedArchetypeIds.ToArray(), __0.ResolvedActiveArchetypeIds.ToArray(),
            __0.ResolvedAvailableCardIds.ToArray(), __0.ResolvedRandomPoolCardIds.ToArray(),__result);
    }
}
