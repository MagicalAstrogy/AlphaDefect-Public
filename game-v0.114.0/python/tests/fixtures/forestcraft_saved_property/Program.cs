using System.Collections;
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;

var serve = args.Contains("--serve");
if (serve) Console.SetOut(Console.Error);
var engine = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(args[0]));
var flags = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static;
engine.GetType("Sts2Headless.GameAssemblies", true)!.GetMethod("Register")!.Invoke(null, null);
if (args.Contains("--miss-completion"))
{
    // Reproduce the missing completion callback while leaving the actual game's
    // model list, saved properties, packet serializer and all gameplay untouched.
    var cacheType = Assembly.Load("sts2").GetType("MegaCrit.Sts2.Core.Multiplayer.Serialization.ModelIdSerializationCache",true)!;
    var lib = Assembly.Load("0Harmony");
    var harmony = lib.GetType("HarmonyLib.Harmony",true)!;
    var method = lib.GetType("HarmonyLib.HarmonyMethod",true)!;
    var owner = Activator.CreateInstance(harmony, "forestcraft.test.saved-properties");
    var callback = Activator.CreateInstance(method, typeof(MissingCompletion).GetMethod("Prefix")!);
    var patch = harmony.GetMethods().Single(x=>x.Name=="Patch" && x.GetParameters().Length>=5 && x.GetParameters()[0].ParameterType==typeof(MethodBase));
    var parameters = new object?[patch.GetParameters().Length];
    parameters[0]=cacheType.GetMethod("Init");parameters[1]=callback;
    patch.Invoke(owner,parameters);
}
engine.GetType("Sts2Headless.Bootstrap",true)!.GetMethod("Init")!.Invoke(null,null);
Type TypeNamed(string name) => AppDomain.CurrentDomain.GetAssemblies().Select(a=>a.GetType(name)).First(t=>t!=null)!;
var cache = TypeNamed("MegaCrit.Sts2.Core.Multiplayer.Serialization.ModelIdSerializationCache");
var inject = TypeNamed("STS2RitsuLib.Interop.Patches.SavedPropertiesTypeCacheInjectionPatch");
var reg = TypeNamed("STS2RitsuLib.Utils.SavedAttachedStateRegistry");
var props = (IDictionary)cache.GetField("_propertyNameToNetIdMap",flags)!.GetValue(null)!;
var names = ((IEnumerable)reg.GetField("RegisteredNames",flags)!.GetValue(null)!).Cast<string>().Order().ToArray();
Console.WriteLine("FC_PROPERTY_TABLE "+JsonSerializer.Serialize(new {
    data=Environment.GetEnvironmentVariable("STS2_GAME_DIR"), ritsu=reg.Assembly.GetName().Version?.ToString(),
    patch=inject.GetFields(flags).Where(f=>f.Name.Contains("omplet")||f.Name.Contains("emaining")).ToDictionary(f=>f.Name,f=>f.GetValue(null)),
    finalized=reg.GetField("_propertyNamesFinalized",flags)?.GetValue(null), pcount=props.Count,
    signatures=inject.GetMethods(flags).Where(f=>f.Name is "Prefix" or "Postfix" or "InjectSyntheticName").Select(f=>f.ToString()).ToArray(),
    names=names.ToDictionary(n=>n,n=>props.Contains(n)?props[n]:null),
    deterministic=TypeNamed("STS2RitsuLib.Content.Patches.ModelIdSerializationCacheDynamicContentPatch").GetProperty("UsesDeterministicCache",flags)?.GetValue(null),
    hash=cache.GetProperty("Hash")!.GetValue(null), bits=cache.GetProperty("PropertyIdBitSize")!.GetValue(null)
}));

if (serve)
{
    engine.GetType("Sts2Headless.Vocab",true)!.GetMethod("Load",flags)!.Invoke(null,new object?[]{null});
    engine.GetType("Sts2Headless.Server",true)!.GetMethod("Run",flags)!.Invoke(null,null);
}

public static class MissingCompletion
{
    public static void Prefix()
    {
        var type=AppDomain.CurrentDomain.GetAssemblies().Select(a=>a.GetType("STS2RitsuLib.Interop.Patches.SavedPropertiesTypeCacheInjectionPatch")).First(x=>x!=null)!;
        type.GetField("_remainingGameplayTypes",BindingFlags.Static|BindingFlags.NonPublic)!.SetValue(null,1000000);
    }
}
