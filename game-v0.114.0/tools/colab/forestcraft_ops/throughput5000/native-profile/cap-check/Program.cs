using System.Reflection;
using System.Runtime.CompilerServices;
using Sts2Headless;
using STS2RitsuLib.Models.Capabilities;

GameAssemblies.Register();
Checks.Run();

static class Checks
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void Run()
    {
        Bootstrap.Init();
        var type = typeof(ModelCapability).Assembly.GetType("STS2RitsuLib.Models.Capabilities.ModelCapabilityHookListeners", true)!;
        var method = type.GetMethod("GetOwnerHookCapabilities", BindingFlags.Static | BindingFlags.NonPublic,
            null, new[] { typeof(IModelCapability[]) }, null)!;
        var count = method.ReturnType.GetProperty("Count")!;
        var indexer = method.ReturnType.GetProperty("Item")!;
        var model = indexer.PropertyType.GetProperty("Model")!;
        T Instance<T>() where T:class => (T)RuntimeHelpers.GetUninitializedObject(typeof(T));
        var first = Instance<Early>();
        var last = Instance<Late>();
        var dynamic = Instance<Mutable>();
        void Expect(IModelCapability[] array, params object[] expected)
        {
            var snap = method.Invoke(null, new object[] {array})!;
            if ((int)count.GetValue(snap)! != expected.Length) throw new Exception("Incorrect count");
            for (int i = 0; i < expected.Length; i++)
            {
                var entry = indexer.GetValue(snap, new object[] {i})!;
                if (!ReferenceEquals(expected[i], model.GetValue(entry))) throw new Exception("Incorrect order or model reference");
            }
        }
        var stable = new IModelCapability[] {last, first};
        Expect(stable, first, last);
        Expect(stable, first, last);
        var changing = new IModelCapability[] {last, dynamic, first};
        dynamic.Enabled = false;
        Expect(changing, first, last);
        dynamic.Enabled = true;
        dynamic.Order = -20;
        Expect(changing, dynamic, first, last);
        dynamic.Order = 20;
        Expect(changing, first, last, dynamic);
        dynamic.Order = 5;
        Expect(changing, first, last, dynamic);
        dynamic.Enabled = false;
        Expect(changing, first, last);
        if (dynamic.Evaluations != 5 || dynamic.Orders != 3) throw new Exception("Dynamic getters were skipped or called twice");
        var distinct = new IModelCapability[] {last, Instance<Early>()};
        Expect(distinct, distinct[1], last);
        Expect(Array.Empty<IModelCapability>());
        Expect(new IModelCapability[] {last}, last);
        Console.WriteLine("Verified constant ordering, replacement array identity, changing eligibility/order and exact dynamic getter counts.");
    }
}
sealed class Early : ModelCapability, IModelCapabilityHookListener
{
    public int OwnerHookOrder => -3;
}
sealed class Late : ModelCapability, IModelCapabilityHookListener
{
    public int OwnerHookOrder => 5;
}
sealed class Mutable : ModelCapability, IModelCapabilityHookListener
{
    public bool Enabled;
    public int Order, Evaluations, Orders;
    public bool ShouldReceiveOwnerHooks { get { Evaluations++; return Enabled; } }
    public int OwnerHookOrder { get { Orders++; return Order; } }
}
